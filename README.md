# Train embedding theo SKU

Project huấn luyện MobileNetV3-Large để tạo embedding 256 chiều cho ảnh sản phẩm.
Thư mục con cấp đầu có thể dùng mã SKU hoặc tên đầy đủ bắt đầu bằng mã SKU tám chữ số như
`10000001_TenSanPham_640g`. Code lấy mã ở đầu làm khóa
chung giữa ba tập ảnh và hai file JSON. Dữ liệu và quá trình train có thể nằm hoàn toàn trên server.

## Clone và cập nhật trên server

Clone một lần vào thư mục code riêng nếu server đang có bản cũ và các file cấu hình.
Với Linux hoặc WSL, đặt `DATA_ROOT` trỏ tới thư mục dữ liệu và `CONFIG_DIR` trỏ tới nơi đang giữ
các file nhãn. Dùng Python 3.10 trở lên trong môi trường có PyTorch phù hợp với GPU của máy.

```bash
git clone https://github.com/khoavd18/train_embedding.git train_embedding_repo
cd train_embedding_repo
DATA_ROOT=/duong-dan/du-lieu
CONFIG_DIR=/duong-dan/cau-hinh
python train.py --data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR" --preflight
```

Với PowerShell, dùng `$DataRoot = 'đường-dẫn-dữ-liệu'` và `$ConfigDir = 'đường-dẫn-cấu-hình'`.
Nếu PyTorch nằm trong một venv khác, gọi trực tiếp `python.exe` của venv đó.

```powershell
python .\train.py --data-root $DataRoot --config-dir $ConfigDir --preflight
```

Sau mỗi lần push, chạy `git pull --ff-only` trong thư mục đã clone. Cấu hình, dữ liệu,
checkpoint và kết quả chạy dùng đường dẫn cục bộ trên server.

## Cấu trúc repo

```text
train.py                  # Preflight và train
evaluate_checkpoint.py    # Chấm checkpoint đã train
sku_embedding/            # Dataset, model, loss, train và đánh giá retrieval
.agents/skills/           # Bộ skill ai-engineer-cv từ ai_skills v1.7.1
```

`--config-dir` mặc định là thư mục repo. Có thể dùng một thư mục bên ngoài để giữ cấu hình.

| Tệp cục bộ | Dùng cho |
| --- | --- |
| `lookalike_groups.json` | Nhóm SKU dễ nhầm, tùy chọn |
| `keyword_labels.json` | Nhãn thuộc tính bao bì, tùy chọn |
| `sku_brands.json` | Bảng `item-code` → brand cho `evaluate_checkpoint.py` |
| `lighting.csv` | Nhãn ánh sáng và mã phiên chụp, tùy chọn |

Tham số trỏ trực tiếp đến một file, như `--keyword-labels` hoặc `--brand-map`, ưu tiên
hơn file cùng loại trong `--config-dir`.

## Bố cục dữ liệu ảnh

| Thư mục | Vai trò |
| --- | --- |
| `cropped_dataset` | Ảnh có nhãn SKU để cập nhật trọng số |
| `gallery` | Ảnh tham chiếu để so khớp bằng cosine similarity |
| `valid` | Ảnh truy vấn để đo Recall@1, Recall@5 và chọn checkpoint |

```text
du-lieu/
  cropped_dataset/
    10000001_TenSanPham_640g/anh-train.png
    10000002_TenSanPham_880g/anh-train.png
  gallery/
    10000001/anh-tham-chieu.png
    10000002/anh-tham-chieu.png
  valid/
    10000001/anh-valid.png
    10000002/anh-valid.png
```

## Kiểm tra dữ liệu trên server

Mở terminal trong thư mục repo đã clone. Thay `/duong-dan/du-lieu` bằng thư mục cha thực tế trên server.

```bash
python train.py --data-root /duong-dan/du-lieu --preflight
```

Nếu dữ liệu ở ba nơi khác nhau, truyền từng đường dẫn.

```bash
python train.py --train-dir /path/cropped_dataset --gallery-dir /path/gallery --valid-dir /path/valid --preflight
```

Lệnh kiểm tra báo số ảnh, mức độ phủ của gallery trên `valid` và các nhóm lookalike có đủ ảnh train.
Code loại khỏi danh sách train và gallery các ảnh trùng byte với `valid` và các bản crop/augmentation
Roboflow nhận ra là cùng ảnh nguồn. Việc lọc diễn ra trong bộ nhớ. Khi còn ít nhất hai SKU train và có
ảnh valid với gallery tham chiếu, có thể chạy train. Báo cáo Recall ghi rõ số ảnh valid có gallery.
Kiểm tra trùng byte chỉ băm những file có kích thước xuất hiện ở nhiều ảnh. Báo cáo
`duplicate_check` cho biết số file và byte đã băm.
Nếu cùng nội dung ảnh được gán nhiều mã SKU, preflight ghi toàn bộ bản sao vào
`label_conflicts`. Pipeline bỏ các bản sao đó khỏi danh sách dùng trong cả ba tập
cho đến khi nhãn được sửa. Các tệp ảnh trên ổ đĩa được giữ nguyên.

### Chạy thử với validation nhỏ từ các folder hiện có

`--max-valid-sources-per-sku 3` chọn tối đa ba ảnh từ các nguồn khác nhau cho mỗi SKU
trong `valid`. Code ưu tiên nguồn đã độc lập với train và gallery. Train và gallery
được lọc theo các ảnh validation đã chọn. Ba folder là đầu vào chỉ đọc, các danh sách
được tạo trong bộ nhớ. Báo cáo ghi riêng số ảnh ban đầu và số ảnh được chọn.

```bash
python train.py --data-root /duong-dan/du-lieu --max-valid-sources-per-sku 3 --preflight
```

Dùng cùng tham số này khi chạy thử để kết quả khớp với preflight. Tăng số nguồn
validation khi cần đo kết quả ổn định hơn theo SKU.

## Màu SKU dưới ánh sáng thường và LED

Chụp cùng SKU ở ánh sáng trung tính và dưới LED thật trên kệ cửa hàng. Dùng cùng thiết bị
hoặc chế độ chụp dự kiến dùng trong app. Ưu tiên các SKU dễ nhầm vì khác màu bao bì.
Xếp ảnh vào thư mục SKU hiện tại và khai báo điều kiện trong `lighting.csv`.

```csv
split,image_path,lighting,capture_id
cropped_dataset,10000001/neutral_01.jpg,neutral,pair_001
cropped_dataset,10000001/led_01.jpg,store_led,pair_001
gallery,10000001/led_reference.jpg,store_led,reference_014
valid,10000001/led_holdout.jpg,store_led,store_b_visit_02
```

`image_path` tính từ thư mục của split. Dùng chung `capture_id` cho ảnh cùng nguồn hoặc cùng
phiên chụp tương ứng. Chọn cửa hàng hoặc phiên chụp độc lập cho `valid`.
Code loại các ảnh train và gallery có cùng mã phiên với `valid` khi có khai báo.
Ảnh chưa gắn nhãn ánh sáng vẫn được đọc và xuất hiện dưới nhóm `unknown` trong báo cáo.

```bash
python train.py --data-root /duong-dan/du-lieu --lighting-manifest /duong-dan/lighting.csv --select-on store_led --preflight
```

Batch lookalike ưu tiên một ảnh `neutral` và một ảnh `store_led` của cùng SKU nếu có đủ hai loại.
`--led-augmentation` thêm biến thiên ám ấm, lạnh hoặc xanh nhẹ và tắt xoay hue ngẫu nhiên.
Biến thiên này là mô phỏng đơn giản. Dùng ảnh LED thật để kiểm tra mức phù hợp.
Báo cáo Recall có các nhóm riêng theo ánh sáng. `--select-on store_led` chọn checkpoint theo
Recall@1 macro của ảnh kệ LED có gallery tham chiếu.

## Nhãn hỗ trợ

Project tự đọc `lookalike_groups.json` và `keyword_labels.json` trong `--config-dir`.

- Nhóm lookalike có ít nhất hai SKU với hai ảnh train mỗi SKU được dùng để tạo
  batch bổ sung và tính triplet loss trên các cặp dễ nhầm.
- Keyword xây vector multi-hot theo thứ tự `vocab`. Đầu dự đoán keyword học từ các
  SKU có nhãn tương ứng. Các SKU khác vẫn được train qua loss phân loại SKU.

Dùng `--lookalike-groups` hoặc `--keyword-labels` để trỏ đến file khác.
Đặt `--lookalike-weight 0 --keyword-weight 0` để chạy baseline phân loại SKU.

## Train trên GPU

Trong môi trường Python có PyTorch CUDA tương thích với server, cài các thư viện còn thiếu và kiểm tra GPU. Trọng số ImageNet sẽ được tải khi khởi tạo lần đầu nếu chưa có trong cache của PyTorch.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python train.py --data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR" --run-name sku_v1 --device cuda
```

Ảnh đầu vào mặc định là 320×320. Dùng `--image-size 224` để chạy lại cấu hình pilot.
Kích thước được lưu trong checkpoint để lúc chấm, build gallery và suy luận dùng
cùng cách resize. Build lại gallery và `brand_index.pt` khi đổi checkpoint triển khai.

`--validate-every 3` giảm số lần tạo lại embedding gallery. Lần đánh giá diễn ra ở epoch
đầu, mỗi bội số của 3 và epoch cuối. Checkpoint được chọn từ các epoch đã đánh giá.

Để chạy thử một epoch khi server chưa có trọng số ImageNet, thêm `--epochs 1 --from-scratch` và dùng tên run khác. Nếu GPU thiếu bộ nhớ, dùng `--batch-size 16`. Nếu server chỉ có CPU, chạy với `--device cpu`.

## Kết quả

Mỗi run tạo một thư mục trong `runs/`.

| Tệp | Nội dung |
| --- | --- |
| `best_model.pth` | Checkpoint có Recall@1 macro cao nhất theo phạm vi validation đã chọn |
| `class_mapping.json` | Mapping mã SKU và tên thư mục train sang chỉ số lớp |
| `metrics.json` | Độ phủ gallery, từng thành phần loss và Recall toàn bộ tập có tham chiếu lẫn nhóm lookalike |

Mỗi SKU được xếp hạng theo điểm cosine cao nhất trong các ảnh gallery của SKU đó. Recall macro cho các SKU có ảnh truy vấn trọng số bằng nhau. Khi gallery có ít hơn năm SKU, Recall@5 dùng toàn bộ số SKU hiện có. Vì `valid` được dùng để chọn checkpoint, muốn đo kết quả cuối cần một tập test độc lập.

## Đánh giá checkpoint theo brand

`evaluate_checkpoint.py` dùng kích thước ảnh trong checkpoint và dựng lại tập validation
theo tùy chọn đã lưu. Bảng `sku_brands.json` trong `--config-dir` cần bao phủ các SKU của
gallery đang chấm. Có thể truyền bảng khác bằng `--brand-map`.

```powershell
python -u -B evaluate_checkpoint.py --checkpoint runs/sku_v1/best_model.pth --data-root $DataRoot --config-dir $ConfigDir --device cuda --workers 4
```

`brand_eval.json` được tạo cạnh checkpoint. Báo cáo so sánh Recall toàn gallery
và Recall trong cùng brand, liệt kê điểm theo brand, nhóm lookalike và các cặp
item code còn nhầm. Phép đo cùng brand lấy brand theo `item_code` thật để đánh giá
riêng model embedding. Ba folder dữ liệu được đọc tại chỗ.
