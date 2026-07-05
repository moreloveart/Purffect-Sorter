import os
import shutil
from ultralytics import YOLO

def main():
    # Khởi tạo mô hình YOLOv8 phiên bản nano (rất nhẹ và nhanh)
    # Lần đầu chạy, code sẽ tự động tải file yolov8n.pt về máy
    model = YOLO('yolov8n.pt')

    # Cài đặt thư mục đầu vào (chứa ảnh lộn xộn) và đầu ra (chứa ảnh đã lọc)
    input_dir = 'raw_photos'
    output_dir = 'cat_photos'

    # Tạo thư mục nếu chưa tồn tại
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Đảm bảo thư mục đầu vào tồn tại để tránh lỗi
    if not os.path.exists(input_dir):
        print(f"Vui lòng tạo thư mục '{input_dir}' và bỏ vài tấm ảnh vào đó để test nhé!")
        return

    print("🚀 Bắt đầu quét ảnh...")

    # Quét từng file trong thư mục đầu vào
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            filepath = os.path.join(input_dir, filename)

            # Chạy model để dự đoán các vật thể trong ảnh
            results = model(filepath, verbose=False)

            # Phân tích kết quả: Kiểm tra xem có nhãn 'cat' không
            has_cat = False
            for r in results:
                for c in r.boxes.cls:
                    # Trong dataset COCO, 'cat' là class số 15
                    if model.names[int(c)] == 'cat':
                        has_cat = True
                        break

            if has_cat:
                print(f"🐈 Phát hiện boss: {filename} -> Đã chuyển!")
                shutil.copy(filepath, os.path.join(output_dir, filename))
                
                # Ở các phiên bản sau, chúng ta có thể nâng cấp thêm hàm crop ảnh,
                # hoặc train thêm model nhỏ để nhận diện riêng ảnh bé mèo đen trắng 
                # và ảnh bé mèo mướp để đưa vào hai folder khác nhau.

    print("🎉 Hoàn tất phân loại!")

if __name__ == "__main__":
    main()