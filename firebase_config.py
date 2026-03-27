import firebase_admin
from firebase_admin import credentials, db

# Cấu hình kết nối Firebase
def initialize_firebase():
    # Đọc khóa cấu hình từ tệp serviceAccountKey.json
    cred = credentials.Certificate(r"D:\Hutech\AI_TRITUENHANTAO\KNN\serviceAccountKey.json")
    
    # Kiểm tra xem ứng dụng Firebase đã được khởi tạo chưa
    if not firebase_admin._apps:
        firebase_admin.initialize_app(cred, {
            "databaseURL": "https://smarthome-550f8-default-rtdb.firebaseio.com/"
        })
        print("✅ Firebase đã được kết nối thành công!")
    else:
        print("Firebase đã được khởi tạo từ trước.")

