# Demo giao thông YOLO11n trên VnTraffic

## Mở demo Windows

1. Cài Python 3.11 64-bit và dùng Chrome hoặc Edge có hỗ trợ H.264.
2. Clone kho mã nguồn hoặc giải nén gói demo vào một thư mục. Mở `run_demo.bat` để chạy máy chủ `127.0.0.1` và mở trình duyệt. Nếu trình duyệt chưa mở, dùng địa chỉ `Local demo` trong cửa sổ lệnh.
3. Chọn **Đếm phương tiện qua vạch** hoặc **Khảo sát mật độ giao thông**. Khi tua, video tạm dừng và số liệu cập nhật theo khung. Đổi tab dừng video đang phát và giữ vị trí xem.

Kho mã nguồn và gói demo có sẵn hai video kết quả YOLO, CSV và bảng số liệu. Đường mở web dùng thư viện chuẩn Python và chạy ngoại tuyến. Dừng máy chủ bằng Ctrl+C hoặc đóng cửa sổ lệnh.

## Đếm phương tiện qua vạch

YOLO11n + ByteTrack dùng lại lượt toàn cảnh đã duyệt. Clip nguồn 1920 × 1080 có 510 khung ở 30 FPS. Luồng cũ thu cảnh về 960 × 540, suy luận PyTorch ở 640 × 384 sau khi đệm theo stride, rồi theo vết và đếm trên mặt phẳng 960 × 540. Vạch ở `x=580, y=315–522` trên mặt phẳng này. Biểu đồ tích lũy theo lớp và chiều dựa trên CSV sự kiện. [CSV sự kiện](comparison/yolo-media/counting-events.csv)

Kết quả đã duyệt là 18/21 lượt đúng xe, lớp và chiều trong khung 0–500, Precision 81,8%, Recall 85,7%. Tổng toàn clip là 23 lượt. Bước xử lý 510 khung của lần đo đã duyệt mất 30,45 giây trên Ryzen 7 7735HS.

## Khảo sát mật độ giao thông

Dùng đúng nguồn VnTraffic và đoạn khung 0–119 của tab mật độ trước đó. YOLO nhận toàn khung giải mã 1920 × 1080. Tensor kiểm tra ở đầu mạng là `1 × 3 × 1088 × 1920`, với 4 pixel đệm ở trên và 4 ở dưới. Hook xác minh kích thước của 120 tensor và đối chiếu giá trị pixel RGB của khung 0 sau chuẩn hóa.

Vùng vàng `x=896–1424, y=830–1020` dùng tọa độ nguồn và chỉ áp dụng sau phát hiện. Tính số hộp ô tô con, xe máy và xe tải có tâm đáy trong hoặc trên biên ở confidence > 0,10. Biểu đồ **Loại xe trong vùng khảo sát ở khung hiện tại** hiển thị cả ba số, kể cả 0. Tổng ba cột bằng số YOLO đang hiển thị. Tham chiếu giữ nguyên 134 hộp thuộc năm ID đã rà. Độ phủ các xe có thể thiếu nhãn ngoài tài liệu GT chưa được đối soát độc lập ở mọi khung.

YOLO khớp số tham chiếu ở 75/120 khung (62,5%), MAE 0,55 xe/khung. Trung vị một lượt đo là 383,11 ms/khung trên CPU với bốn luồng PyTorch. Đo lời gọi detector, gồm tiền xử lý và hậu xử lý, sau bảy lần gọi làm nóng/kiểm chứng. Video web được xử lý sẵn. [CSV theo khung](comparison/yolo-media/density-frames.csv) · [Cấu hình và kết quả](comparison/yolo-media/density-summary.json)

## Tái lập trong PowerShell

Các lệnh chạy mô hình cần môi trường Python của dự án. Lần chạy CLI đầu tiên cần Internet để tải clip nguồn, trọng số YOLO11n nếu chưa có trong `assets/` và cài các thư viện. Cần FFmpeg trên `PATH` để xuất video web.

```powershell
.\run_demo.bat --headless --detector yolo
$run = 'outputs/yolo/THU_MUC_LUOT_CHAY'
.\.venv\Scripts\python.exe evaluate.py $run
ffmpeg -y -i "$run/tracked.mp4" -vf 'crop=960:540:0:0' -frames:v 510 -an -c:v libx264 -crf 18 -preset fast -g 10 -threads 4 -pix_fmt yuv420p -movflags +faststart comparison/yolo-media/counting.mp4
Copy-Item "$run/events.csv" comparison/yolo-media/counting-events.csv
.\.venv\Scripts\python.exe density_native.py
.\.venv\Scripts\python.exe -m unittest -q test_counting test_evaluate
```

Để tái tạo ba cột lớp từ `density-boxes.csv` đã lưu, dùng `.\.venv\Scripts\python.exe density_native.py --classes-from-cache`.

`--resume` tiếp tục lượt CLI từ checkpoint, ví dụ `.\run_demo.bat --headless --resume $run`. Bảng tab đếm ghi số đo của lượt đã duyệt. Khi thay lượt video/CSV để trình chiếu, cập nhật bảng trong `comparison/index.html` bằng bảng của chính lượt được dùng.

## Nguồn

*Vehicle Tracking Dataset*, Le Thi-Nhung và cộng sự, Zenodo 18195750. Bản ghi ghi nguồn đoạn VnTraffic là kênh chính thức của HTV Hà Nội và giấy phép bộ dữ liệu là CC BY 4.0. Bản phát demo thêm hộp nhận diện, vạch đếm hoặc vùng đo. [Bản ghi Zenodo](https://zenodo.org/records/18195750) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Demo dùng mô hình YOLO11n và bản triển khai ByteTrack của Ultralytics. [Tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11/)
