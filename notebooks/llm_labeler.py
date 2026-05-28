import os
import sys
import re
import json
import time
import requests
import unicodedata
import threading
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# Reconfigure stdout to use UTF-8 to prevent encoding errors on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = "gpt-4o-mini"
API_URL = "https://api.openai.com/v1/chat/completions"
MAX_WORKERS = 5  # Số lượng luồng song song tối ưu để tránh rate limit TPM

# Paths
# Adjust working directory to script location to ensure relative paths work
if os.path.dirname(__file__):
    os.chdir(os.path.dirname(__file__))

DATA_DIR = os.path.join("..", "data")
CRAWLED_CLEANED_CSV = os.path.join(DATA_DIR, "cleaned_data.csv")
VSA_TRAIN_CSV = os.path.join(DATA_DIR, "vsa_food_rv_train.csv")
VSA_TEST_CSV = os.path.join(DATA_DIR, "vsa_food_rv_test.csv")
CACHE_FILE = os.path.join(DATA_DIR, "vsa_label_cache.json")
OUTPUT_CSV = os.path.join(DATA_DIR, "cleaned_data1.csv")

# Ensure DATA_DIR exists
os.makedirs(DATA_DIR, exist_ok=True)

# Lock for thread-safe cache file access
cache_lock = threading.Lock()

# ----------------- CLEANING FUNCTIONS -----------------
vietnamese_diacritics = re.compile(r'[áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđĐ]')
vietnamese_vocab = {
    'va', 'thi', 'ma', 'la', 'cho', 'cua', 'co', 'khong', 'di', 'an', 'ngon', 'quan', 
    'duoc', 'ne', 'qua', 'nha', 'anh', 'chi', 'em', 'chat', 'luong', 'dich', 'vu', 
    'khach', 'hang', 'nhan', 'vien', 'ban', 'ghe', 'phong', 'dep', 'gia', 're', 
    'tot', 'ok', 'oke', 'view', 'phuc', 'vu', 'mon', 'uong', 'nhon', 'ko', 'dc', 
    'k', 'kh', 'đc', 'on', 'truoc', 'sau', 'trong', 'ngoai', 'tren', 'duoi', 'ra', 
    'vao', 'den', 'toi', 'noi', 'lam', 'rat', 'qua', 'nhe', 'nhi', 'ha', 'ma', 'he', 
    'com', 'bun', 'pho', 'lau', 'nuoc', 'xuat', 'sac', 'dinh', 'tuyet', 'voi', 
    'nhiet', 'tinh', 'than', 'thien', 'vui', 've', 'thoai', 'mai', 'sach', 'se',
    'dong', 'duc', 'cho', 'doi', 'mat', 've', 'sinh', 'mat', 'me', 'rong', 'rai',
    'am', 'cung', 'sang', 'trong', 'binh', 'dan', 'via', 'he', 'viahe', 'via-he',
    'via_he', 'nho', 'to', 'lon', 'be', 'nhieu', 'it', 'vcl', 'vcc', 'vc', 'oki',
    'okela', 'te', 'kem', 'chuoi', 'bth', 'binh', 'thuong', 'oi', 'troi', 'ote',
    'dat', 'nuoc', 'lau', 'nuong', 'ran', 'luoc', 'xao', 'kho', 'hap', 'canh',
    'rau', 'thit', 'ga', 'bo', 'heo', 'lon', 'vit', 'ca', 'tom', 'cua', 'muc',
    'nem', 'gio', 'cha', 'goi', 'nom', 'mam', 'muoi', 'duong', 'ot', 'tieu'
}
english_vocab = {
    'the', 'and', 'to', 'of', 'a', 'is', 'in', 'it', 'you', 'that', 'he', 'was', 
    'for', 'on', 'are', 'as', 'with', 'his', 'they', 'i', 'at', 'be', 'this', 
    'have', 'from', 'or', 'one', 'had', 'by', 'word', 'but', 'not', 'what', 'all', 
    'were', 'we', 'when', 'your', 'can', 'said', 'there', 'use', 'an', 'each', 
    'which', 'she', 'do', 'how', 'their', 'if', 'will', 'up', 'other', 'about', 
    'out', 'many', 'then', 'them', 'these', 'so', 'some', 'her', 'would', 'make', 
    'like', 'him', 'into', 'has', 'look', 'two', 'more', 'write', 'go', 'see', 
    'no', 'way', 'could', 'people', 'my', 'than', 'first', 'water', 'been', 'call', 
    'who', 'oil', 'its', 'now', 'find', 'long', 'down', 'day', 'did', 'get', 'come', 
    'made', 'may', 'part', 'recommend', 'recommended', 'highly', 'good', 'friendly',
    'staff', 'delicious', 'yummy', 'great', 'awesome', 'place', 'villa', 'hotel',
    'resort', 'service', 'nice', 'best', 'love', 'worst', 'bad', 'dirty', 'clean',
    'chicken', 'beef', 'pork', 'fish', 'noodle', 'rice', 'soup', 'price', 'cheap',
    'expensive'
}

def is_vietnamese(text):
    if not isinstance(text, str):
        return False
    if vietnamese_diacritics.search(text):
        return True
    norm_text = re.sub(r'(\w)\1{2,}', r'\1', text.lower())
    words = re.findall(r'\b\w+\b', norm_text)
    if not words:
        return False
    vn_matches = sum(1 for w in words if w in vietnamese_vocab)
    en_matches = sum(1 for w in words if w in english_vocab)
    if vn_matches > en_matches:
        return True
    if vn_matches > 0 and en_matches == 0:
        return True
    return False

def clean_and_normalize(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize('NFC', text)
    text = text.lower()
    text = re.sub(r'(\w)\1{2,}', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ----------------- CACHE MANAGEMENT -----------------
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Lỗi đọc file cache: {e}. Tạo cache mới.")
    return {}

def save_cache(cache):
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Lỗi ghi file cache: {e}")

# ----------------- LLM BATCH CALL (OPENAI) -----------------
def get_batch_labels_from_api(reviews):
    """
    Call OpenAI API to label a batch of reviews.
    Returns a list of integer labels.
    """
    headers = {
        'Authorization': f'Bearer {API_KEY}',
        'Content-Type': 'application/json'
    }
    
    # Format reviews with IDs for the prompt
    formatted_reviews = ""
    for idx, r in enumerate(reviews):
        formatted_reviews += f"rev_{idx}: \"\"\"{r}\"\"\"\n"
        
    prompt = f"""You are an expert Vietnamese restaurant review sentiment analysis annotator. Your goal is to classify review sentiments into three classes: 0 (Negative), 1 (Neutral), and 2 (Positive).

CRITERIA:
- **Positive (2)**: The review expresses satisfaction, praise, endorsement, or recommendation. Examples:
  * Praise about food/drinks ("ngon", "vừa vị", "hợp khẩu vị", "ổn", "oke", "tươi ngon").
  * Praise about service ("nhiệt tình", "vui vẻ", "thân thiện", "chu đáo", "nhanh chóng").
  * Praise about environment/price ("sạch sẽ", "thoáng", "rẻ", "phải chăng", "view đẹp").
  * Intention to return ("sẽ quay lại", "ủng hộ tiếp").
  * Even if there is a minor critique or mixed feeling, if the overall tone is satisfied/appreciative (e.g., "đồ ăn ngon, phục vụ hơi chậm tí nhưng vẫn ok", "đồ ăn hơi dầu, giá hơi cao tí nhưng cô chú nhiệt tình", "mái tôn nóng, ăn ngon rẻ"), label as Positive (2).

- **Negative (0)**: The review expresses dissatisfaction, disappointment, complaints, or anger. Examples:
  * Complaining about food ("dở", "không ngon", "tanh", "cháy", "nguội", "không đáng tiền").
  * Complaining about service ("chậm chạp", "thái độ kém", "khó chịu", "đợi lâu").
  * Complaining about hygiene/environment ("bẩn", "không sạch sẽ", "nóng nực", "chật chội").
  * High price complaints ("quá đắt", "đậu đắt").
  * Intention to avoid ("không quay lại", "tránh xa").

- **Neutral (1)**: The review is neutral, mixed, or mediocre. Examples:
  * Purely factual descriptions without any positive or negative sentiment (e.g., "quán bán từ 9h sáng", "quán nằm ở ngã tư").
  * Truly balanced mixed reviews where the positive and negative aspects cancel each other out (e.g., "đồ ăn ngon nhưng nhân viên rất vô lễ", "không gian đẹp nhưng đồ ăn dở tệ").
  * Expressing a neutral, mediocre, or average opinion (e.g., "ăn tạm được", "bình thường", "không có gì đặc sắc").

Please classify the following reviews based on these strict definitions.
You must return a JSON object with a single key 'labels' containing a dictionary that maps each review ID (e.g. "rev_0", "rev_1") to its integer label (0, 1, or 2).
Example: {{"labels": {{"rev_0": 2, "rev_1": 0}}}}

Reviews:
{formatted_reviews}"""

    data = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"}
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=data, timeout=30)
        if response.status_code == 200:
            result = response.json()
            try:
                content = result['choices'][0]['message']['content'].strip()
                labels_dict = json.loads(content).get('labels', {})
                
                # Extract labels in original order using review IDs
                labels = []
                for idx in range(len(reviews)):
                    key = f"rev_{idx}"
                    if key in labels_dict:
                        labels.append(int(labels_dict[key]))
                    else:
                        print(f"Lỗi: Không tìm thấy khóa {key} trong phản hồi của mô hình.")
                        return None
                return labels
            except Exception as e:
                print(f"Lỗi phân tích phản hồi từ OpenAI: {e}. Nội dung phản hồi: {response.text}")
        else:
            print(f"Lỗi API HTTP {response.status_code}: {response.text}")
    except Exception as e:
        print(f"Lỗi kết nối API: {e}")
    return None

# ----------------- THREAD WORKER -----------------
def process_batch(batch, batch_idx, total_batches):
    """Worker function to process a single batch."""
    # print(f"Đang gửi lô {batch_idx}/{total_batches} ({len(batch)} câu)...")
    labels = None
    retries = 4
    for r in range(retries):
        labels = get_batch_labels_from_api(batch)
        if labels is not None:
            break
        wait_time = (r + 1) * 5
        print(f"Lô {batch_idx} gặp lỗi. Thử lại lần {r+1}/{retries} sau {wait_time} giây...")
        time.sleep(wait_time)
        
    if labels is not None:
        with cache_lock:
            # Thread-safe read, update and save
            cache = load_cache()
            for review, label in zip(batch, labels):
                cache[review] = label
            save_cache(cache)
        # Print progress briefly
        # sys.stdout.write(f"\r[Progress] Đã hoàn thành lô {batch_idx}/{total_batches}!")
        # sys.stdout.flush()
    else:
        print(f"\n[!] Lô {batch_idx}/{total_batches} thất bại sau {retries} lần thử.")

# ----------------- MAIN PROCESSING PIPELINE -----------------
def main():
    print("=== PIPELINE GÁN NHÃN LLM SONG SONG & GỘP DATA ===")
    
    # 1. Load Crawled Cleaned Data
    if not os.path.exists(CRAWLED_CLEANED_CSV):
        print(f"Lỗi: Không tìm thấy file đã dọn dẹp {CRAWLED_CLEANED_CSV}!")
        sys.exit(1)
    df_crawled = pd.read_csv(CRAWLED_CLEANED_CSV)
    print(f"Đã nạp {len(df_crawled)} dòng dữ liệu cào.")
    
    # 2. Load VSA Datasets
    if not os.path.exists(VSA_TRAIN_CSV) or not os.path.exists(VSA_TEST_CSV):
        print("Lỗi: Thiếu file vsa_food_rv_train.csv hoặc vsa_food_rv_test.csv trong thư mục data!")
        sys.exit(1)
        
    print("\n--- Đang đọc và dọn dẹp tập VSA Train ---")
    df_train = pd.read_csv(VSA_TRAIN_CSV).dropna(subset=['Comment']).drop_duplicates(subset=['Comment'])
    df_train['cleaned'] = df_train['Comment'].apply(clean_and_normalize)
    df_train = df_train[df_train['cleaned'].apply(is_vietnamese)]
    df_train['word_count'] = df_train['cleaned'].apply(lambda x: len(x.split()))
    df_train = df_train[df_train['word_count'] >= 5]
    print(f"VSA Train sau dọn dẹp: {len(df_train)} dòng")
    
    print("\n--- Đang đọc và dọn dẹp tập VSA Test ---")
    df_test = pd.read_csv(VSA_TEST_CSV).dropna(subset=['Comment']).drop_duplicates(subset=['Comment'])
    df_test['cleaned'] = df_test['Comment'].apply(clean_and_normalize)
    df_test = df_test[df_test['cleaned'].apply(is_vietnamese)]
    df_test['word_count'] = df_test['cleaned'].apply(lambda x: len(x.split()))
    df_test = df_test[df_test['word_count'] >= 5]
    print(f"VSA Test sau dọn dẹp: {len(df_test)} dòng")
    
    # Thu thập tất cả các review VSA độc bản cần gán nhãn
    all_vsa_reviews = list(set(df_train['cleaned'].tolist() + df_test['cleaned'].tolist()))
    print(f"\nTổng số lượng đánh giá VSA độc bản cần gán nhãn: {len(all_vsa_reviews)}")
    
    # Load Cache
    cache = load_cache()
    to_label = [r for r in all_vsa_reviews if r not in cache]
    print(f"Đã có trong Cache: {len(all_vsa_reviews) - len(to_label)} dòng. Cần gán nhãn mới: {len(to_label)} dòng.")
    
    # Nếu cần gán nhãn mới
    if to_label:
        batch_size = 25
        batches = [to_label[i:i+batch_size] for i in range(0, len(to_label), batch_size)]
        total_batches = len(batches)
        
        print(f"\nBắt đầu gán nhãn song song với {MAX_WORKERS} luồng...")
        
        # Thử 1 lô đầu tiên để kiểm tra API key
        test_batch = batches[0]
        print(f"Đang kiểm tra API Key với lô đầu tiên (25 câu)...")
        test_labels = get_batch_labels_from_api(test_batch)
        
        if test_labels is None:
            print("\n[!] THÔNG BÁO: Không thể gọi thành công API OpenAI với Key đã cung cấp.")
            print("[!] Vui lòng kiểm tra lại cấu hình key hoặc số dư tài khoản của bạn.")
            print("[!] Tiến trình tạm dừng. Lưu lại những kết quả đã có sẵn.")
        else:
            # Lưu lô test vào cache
            with cache_lock:
                cache = load_cache()
                for review, label in zip(test_batch, test_labels):
                    cache[review] = label
                save_cache(cache)
            print("API hoạt động bình thường! Đang chạy gán nhãn song song...")
            
            # Bỏ lô đầu đã chạy thành công khỏi danh sách chạy song song
            remaining_batches = batches[1:]
            
            # Khởi chạy ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {
                    executor.submit(process_batch, remaining_batches[idx], idx + 2, total_batches): idx
                    for idx in range(len(remaining_batches))
                }
                
                completed = 1
                for future in as_completed(futures):
                    completed += 1
                    # Monitor errors
                    try:
                        future.result()
                    except Exception as e:
                        print(f"\nLỗi luồng: {e}")
                    # Print simple progress indicator
                    sys.stdout.write(f"\rTiến trình: {completed}/{total_batches} lô đã xử lý...")
                    sys.stdout.flush()
            print("\nHoàn thành gán nhãn toàn bộ các lô!")
                    
    # Reload cache sau khi chạy
    cache = load_cache()
    
    # 3. Áp dụng nhãn đã gán cho tập VSA Train và Test
    print("\n--- Đang ánh xạ nhãn cảm xúc từ cache vào dữ liệu ---")
    
    # Tập Train
    df_train['Rating'] = df_train['cleaned'].map(cache)
    df_train_labeled = df_train.dropna(subset=['Rating'])
    df_train_final = df_train_labeled[['cleaned', 'Rating']].rename(columns={'cleaned': 'Comment'})
    df_train_final['Rating'] = df_train_final['Rating'].astype(int)
    print(f"Đã gán nhãn thành công cho {len(df_train_final)} dòng VSA Train.")
    
    # Tập Test
    df_test['Rating'] = df_test['cleaned'].map(cache)
    df_test_labeled = df_test.dropna(subset=['Rating'])
    df_test_final = df_test_labeled[['cleaned', 'Rating']].rename(columns={'cleaned': 'Comment'})
    df_test_final['Rating'] = df_test_final['Rating'].astype(int)
    print(f"Đã gán nhãn thành công cho {len(df_test_final)} dòng VSA Test.")
    
    # 4. Gộp toàn bộ 3 tập dữ liệu
    print("\n--- Đang tiến hành gộp tập dữ liệu ---")
    df_crawled_final = df_crawled[['Comment', 'Rating']]
    
    combined_df = pd.concat([df_crawled_final, df_train_final, df_test_final], ignore_index=True)
    
    # Lưu file kết quả
    try:
        combined_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print(f"\n---> ĐÃ LƯU THÀNH CÔNG FILE GỘP: {OUTPUT_CSV}")
    except PermissionError:
        fallback_path = OUTPUT_CSV.replace(".csv", "_new.csv")
        combined_df.to_csv(fallback_path, index=False, encoding='utf-8-sig')
        print(f"\n[!] CẢNH BÁO: File {OUTPUT_CSV} đang bị mở ở ứng dụng khác (như Excel) và bị khóa.")
        print(f"---> Đã lưu tạm thời vào file mới: {fallback_path}")
    print(f"---> Tổng số lượng dòng dữ liệu: {len(combined_df)}")
    
    print("\nChi tiết thành phần:")
    print(f" - Dữ liệu cào: {len(df_crawled_final)} dòng")
    print(f" - VSA Train: {len(df_train_final)} dòng")
    print(f" - VSA Test: {len(df_test_final)} dòng")
    
    print("\nPhân phối nhãn trong file gộp:")
    label_counts = combined_df['Rating'].value_counts()
    for l, c in label_counts.items():
        name = "Tích cực (2)" if l == 2 else ("Trung tính (1)" if l == 1 else "Tiêu cực (0)")
        print(f" - {name}: {c} dòng")

if __name__ == "__main__":
    main()
