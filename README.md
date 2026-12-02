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

### Train theo cặp ảnh cùng SKU dưới hai điều kiện sáng

`--cross-light-weight` thêm loss giảm khoảng cách cosine giữa ảnh `neutral` và `store_led`
của cùng SKU. Model vẫn học phân loại SKU, giữ đầu ra 256 chiều và nhận một crop khi suy luận.
Hai ảnh có thể từ các lần chụp khác nhau nếu cùng `item-code` và điều kiện sáng đã được xác nhận.

Preflight báo số SKU có hai loại ảnh và `train.cross_light_pair_capacity`, số cặp tối đa
khi mỗi ảnh chỉ được dùng một lần trong các batch cặp ánh sáng của một epoch. Ảnh chỉ có một
loại ánh sáng vẫn đi qua các batch train thông thường.

```powershell
python .\train.py --data-root $DataRoot --config-dir $ConfigDir --cross-light-weight 0.2 --preflight
```

Để thử, giữ `--cross-light-weight 0.2` và đặt `--lookalike-weight 0 --keyword-weight 0`.
So với một run cùng dữ liệu, cùng seed và `--cross-light-weight 0`, giá trị mặc định.
Dùng ảnh LED đã xác nhận SKU từ phiên chụp riêng để so Recall@1 trong brand và giữ một tập
ảnh ánh sáng thường để kiểm tra chất lượng ở điều kiện đó.

## Nhãn hỗ trợ

Project tự đọc `lookalike_groups.json` và `keyword_labels.json` trong `--config-dir`.

- Nhóm lookalike có ít nhất hai SKU với hai ảnh train mỗi SKU được dùng để tạo
  batch bổ sung và tính triplet loss trên các cặp dễ nhầm.
- Keyword xây vector multi-hot theo thứ tự `vocab`. Đầu dự đoán keyword học từ các
  SKU có nhãn tương ứng. Các SKU khác vẫn được train qua loss phân loại SKU.

Dùng `--lookalike-groups` hoặc `--keyword-labels` để trỏ đến file khác.
Đặt `--lookalike-weight 0 --keyword-weight 0 --cross-light-weight 0` để chạy baseline phân loại SKU.

## Thử đầu phân loại cosine

`--cosine-scale 60` dùng cosine softmax lúc train, với một vector lớp cho mỗi SKU.
Đầu này chuẩn hóa vector sau dropout và trọng số lớp, rồi nhân cosine với hệ số đã chọn.
`--cosine-scale 0` chọn đầu tuyến tính. Khi bỏ qua tham số, `--resume` lấy hệ số từ
checkpoint. Lượt train mới hoặc checkpoint cũ dùng mặc định 0.

So hai lượt xuất phát từ cùng checkpoint, với cùng dữ liệu, augmentation, seed và
số bước train. Chấm embedding của checkpoint đã train bằng `evaluate_checkpoint.py`.

## Thử đặc trưng từ block 12

`--mid-features` lấy trung bình không gian ở block 12 và block cuối của MobileNetV3.
Hai vector được nối thành đầu vào 1.072 chiều của phép chiếu về embedding 256 chiều.
Khi bắt đầu từ checkpoint chỉ dùng block cuối, các trọng số cũ được nạp, 112 cột
mới được khởi tạo bằng 0 và optimizer được khởi tạo lại. Khi resume checkpoint đã
có nhánh block 12, trainer và evaluator đọc cấu hình từ checkpoint.

Để đo riêng tác động của nhánh, dùng cùng checkpoint khởi đầu và cùng tham số train.
Chấm `last_checkpoint.pth` của hai lượt ở cùng epoch bằng `evaluate_checkpoint.py`.

## Thử GeM pooling

`--gem-pooling` pha AvgPool với GeM (`p=3`) ở block cuối. Hệ số `GeM mix` bắt đầu
bằng 0 nên đầu ra lúc khởi tạo giống AvgPool. Sau mỗi bước optimizer, hệ số được
giới hạn trong khoảng 0 đến 1. Log cuối epoch và `metrics.json` ghi giá trị này.

Khi thêm GeM lúc resume, trainer nạp trọng số cũ và khởi tạo lại optimizer. Lần
resume sau dùng cấu hình GeM trong checkpoint. Để đo riêng tác động của GeM, giữ
cùng cấu hình train và chấm `last_checkpoint.pth` của hai lượt ở cùng epoch.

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

Khi chạy trong terminal, thanh tiến độ kiểu YOLO hiển thị epoch, VRAM, loss, kích
thước ảnh, số batch và ETA. Gallery và validation có thanh riêng. Mặc định cập
nhật các giá trị loss mỗi 50 batch. Khi chuyển hướng đầu ra vào file, chương trình
ghi các dòng tiến độ thay cho thanh. Dùng `--log-every 25` để cập nhật thường hơn
hoặc `--log-every 0` để chỉ giữ log tóm tắt.

Sau mỗi lần validation, log báo Macro R@1 và R@5, số crop có tham chiếu, cùng
Macro R@1 và số crop của nhóm lookalike và LED. Dòng Best ghi epoch được chọn và
phạm vi dùng để xếp hạng checkpoint.

Để chạy thử một epoch khi server chưa có trọng số ImageNet, thêm `--epochs 1 --from-scratch` và dùng tên run khác. Nếu GPU thiếu bộ nhớ, dùng `--batch-size 16`. Nếu server chỉ có CPU, chạy với `--device cpu`.

## Tiếp tục train sau khi dừng

Dùng lại cấu hình của run trước, thêm `--resume` và đặt tên run mới. `--epochs`
là số epoch đích tính từ đầu. Ví dụ checkpoint đã lưu epoch 12 sẽ tiếp tục từ
epoch 13 khi chạy lệnh sau.

```bash
python train.py --data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR" --run-name sku_v1_resume --device cuda --epochs 30 --resume runs/sku_v1/last_checkpoint.pth
```

`last_checkpoint.pth` cập nhật sau mỗi epoch và lưu cả trạng thái optimizer.
Nếu run cũ chỉ có `best_model.pth`, truyền đường dẫn file đó cho `--resume`.
Lần chạy tiếp sẽ dùng trọng số ở epoch ghi trong file và khởi tạo optimizer mới.

## Fine-tune khi bổ sung dữ liệu hoặc keyword

Dùng `--finetune CHECKPOINT` để bắt đầu một run mới từ trọng số đã học. Khác với
`--resume`, chế độ này đếm epoch từ 1, khởi tạo optimizer mới và không mang theo
lịch sử hoặc điểm best của bộ validation cũ. `--epochs 5` nghĩa là thêm 5 epoch
trong run mới. `--head-epochs` điều khiển số epoch warm-up của run mới.

Giữ nguyên mapping SKU và kích thước ảnh của checkpoint. Nếu thêm keyword,
giữ nguyên thứ tự toàn bộ từ cũ rồi nối từ mới vào cuối vocabulary. Trainer sao
chép các hàng weight/bias cũ sang keyword head lớn hơn; các hàng mới giữ khởi tạo
ban đầu. Ví dụ 200 → 221 từ giữ nguyên 200 hàng đã học và thêm 21 hàng mới.
Không chấp nhận xóa, đổi tên hoặc đảo thứ tự từ. `--resume` vẫn yêu cầu vocabulary
giống hệt checkpoint; không dùng đồng thời `--resume` và `--finetune`.

Có thể kiểm tra dữ liệu và khả năng chuyển keyword head bằng lệnh chỉ đọc sau;
`--preflight` không chạy train hoặc tạo run:

```bash
python train.py --data-root "$DATA_ROOT" --config-dir "$CONFIG_DIR" --image-size 320 --finetune runs/sku_v1/best_model.pth --preflight
```

## Chuẩn bị dữ liệu trên Ubuntu/WSL

Với ba thư mục có sẵn trên server, có thể tạo một view bằng symlink để giữ nguyên
ảnh và thư mục gốc. Nếu đã xác minh một mã SKU ở `valid` bị ghi sai, đặt mapping
`{"mã_cũ_8_chữ_số": "mã_đúng_8_chữ_số"}` trong một JSON riêng ngoài Git.
Mã đúng phải có sẵn ở cả train và gallery; công cụ không tự đoán nhãn, không gộp
thư mục và không ghi đè view đã tồn tại. Chạy công cụ bằng Python trong Ubuntu/WSL.

```bash
python3 prepare_server_data.py --data-root "$DATA_ROOT" --output-root "$VIEW_ROOT" --valid-sku-aliases "$CONFIG_DIR/valid_sku_aliases.json"
python3 train.py --data-root "$VIEW_ROOT" --config-dir "$CONFIG_DIR" --max-valid-sources-per-sku 3 --image-size 320 --preflight > "$VIEW_ROOT/preflight.json"
```

Kiểm tra báo cáo mới trước khi train vì sửa mã có thể thay đổi số ảnh được giữ lại.
`--max-valid-sources-per-sku 3` giữ tối đa ba nguồn ảnh khác nhau cho mỗi SKU để
validation, đồng thời loại ảnh train/gallery chung nguồn với phần valid đã chọn.
Đây là một validation view nhỏ; không coi toàn bộ folder `valid` gốc là test
độc lập sau khi train bằng view này. Preflight không xác minh nhãn ảnh bằng mắt.

Một model mới cho tập SKU khác dùng khởi tạo ImageNet mặc định. `--resume` và
`--finetune` yêu cầu mapping SKU giống checkpoint; không dùng chúng để đổi số lớp.
Hai file lookalike và keyword dùng chung được theo dõi trong repo (42 nhóm và
221 keyword). `git pull` cập nhật chúng. Brand map, lighting, ảnh và checkpoint
vẫn là dữ liệu riêng trên server. `--config-dir` khác repo sẽ ưu tiên cấu hình
tại thư mục đó; không tự trộn hai bộ keyword.

## Chạy recipe trên Linux server

Cài cặp PyTorch/torchvision CUDA phù hợp với GPU trong venv theo
[hướng dẫn PyTorch](https://pytorch.org/get-started/locally/), rồi chạy
`python -m pip install -r requirements.txt` không kèm `--upgrade`. Không cài
venv Windows vào WSL. Runtime chỉ cần torch, torchvision, Pillow và tqdm;
không cần OpenCV hoặc pandas.

```bash
export PYTHON=python3
export DATA_ROOT=/home/pot/sku_detection_project
export OUT_DIR=/home/pot/train_embedding/runs
export BATCH_SIZE=32 WORKERS=0 EVAL_WORKERS=0
bash scripts/run_server_train.sh preflight
bash scripts/run_server_train.sh smoke
bash scripts/run_server_train.sh train_full
# Run đối chứng riêng, cùng seed/data/augmentation/schedule, tắt hai loss hỗ trợ:
bash scripts/run_server_train.sh train_baseline
# Chạy sau train, dùng đường dẫn checkpoint thực tế:
bash scripts/run_server_train.sh eval_full "$OUT_DIR/<run>/best_model.pth"
```

`preflight` in JSON ra stdout, không train. `smoke` mở backbone và chạy tối đa
50 batch train rồi đánh giá gallery/valid đã chọn; không phải một epoch đầy đủ
hay kết quả chất lượng để deploy. `SMOKE_BATCHES` đổi giới hạn này. Scan chống
trùng/lọt dữ liệu vẫn chạy đầy đủ. Metrics ghi `train_seconds`,
`peak_cuda_allocated_bytes`, `host_memory`; log có VRAM/RAM/ETA.
`train_full` và `train_baseline` chạy 25 epoch, 3 epoch đầu warm-up, sau đó
cosine decay từ LR backbone 1e-4 / head 1e-3 tới 5% LR ban đầu. Recipe dùng
`shelf_led` và consistency 0,2; đây là cấu hình thử nghiệm, chưa có bằng chứng
vượt baseline trên dữ liệu server. Single batch 64 tạo hai view (128 tensor);
nếu OOM giảm tiếp `BATCH_SIZE=16`. Mặc định khởi tạo MobileNetV3-Large từ pretrained
ImageNet trong một run mới; `FROM_SCRATCH=1` chọn random init khi thật sự cần.
Không nạp checkpoint local khác mapping SKU trong recipe này.

`RUN_NAME` tùy chọn để đặt tên run; mặc định tự tạo tên theo thời gian. `CONFIG_DIR`
mặc định là repo. `DRY_RUN=1 bash scripts/run_server_train.sh train_full` chỉ in
lệnh. `PYTHON` có thể là đường dẫn đầy đủ tới Python trong venv.
`--max-train-batches` chỉ dùng để smoke/debug; `train_full` không có giới hạn này.

`eval_full` bỏ giới hạn 3 nguồn/SKU, báo Overall và Lookalike Macro/Micro R@1/R@3/R@5.
Gallery vẫn được lọc theo nguồn valid đang chấm. Vì một số valid ngoài view nhỏ có
thể đã chung nguồn với train, báo cáo được đánh dấu **diagnostic**, không phải test
độc lập. Muốn đo test độc lập cần nhóm chụp chưa dùng trong train từ đầu. SKU thiếu
gallery được ghi rõ và bỏ khỏi phần chấm có tham chiếu. Không có brand map đầy đủ
thì vẫn chấm Overall/Lookalike, không đoán brand hoặc xuất điểm same-brand giả.

`source_families_shared_with_valid` đếm nguồn trùng **trước khi loại ảnh**;
`source_families_retained_with_valid` và `validation_leakage_check` kiểm tra phần
giao **sau lọc** với valid đang hoạt động, phải bằng 0. Ngoài metadata nguồn đã có,
code không thể tự xác minh mọi lượt chụp chưa được ghi nhãn.

Chạy unit tests (CPU, không GPU training):

```bash
python -B -m unittest discover -s tests -v
```

## WSL2 có áp lực RAM

Chạy Python và repo trong phân vùng Linux khi dữ liệu ở Linux. Launcher mặc định
batch 32, train workers 0, eval workers 0, không pin host memory và không giữ worker.
`--prefetch-factor 1` chỉ được chuyển vào DataLoader nếu số worker lớn hơn 0.
Có thể tăng `WORKERS=1` hoặc `2` sau khi đo ổn định. `--eval-workers` tách riêng
gallery/valid khỏi worker train; worker đánh giá luôn nonpersistent để tránh giữ
ba pool cùng lúc. `--pin-memory` và `--persistent-workers` là các tùy chọn bật lại
khi đã đo đủ RAM. Log và checkpoint ghi cấu hình loader thực tế.

Launcher dùng `FILE_CACHE_POLICY=drop-after-read`: sau khi hash hoặc decode ảnh,
gửi `POSIX_FADV_DONTNEED` cho **file vừa đọc**, không xả cache toàn hệ thống và
không sửa/xóa file nguồn. Đây là yêu cầu best-effort tới kernel Linux, không phải
giới hạn RAM hay bằng chứng nguyên nhân hết RAM. Có thể tăng I/O ở những lần đọc
lại; `FILE_CACHE_POLICY=normal` giữ cache bình thường khi RAM đã đủ. CLI trực tiếp
vẫn mặc định `normal`. Xem [Linux fadvise](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html).

VERIFIED bằng CPU tests: hash, tensor ảnh thường/LED và lựa chọn valid giống nhau
giữa hai chế độ; loader một worker đọc được dual-view với prefetch 1. NOT TESTED:
mức giảm RAM và tăng tốc trên RTX 5060 Ti/WSL của server.

Preset khởi đầu cho **host 32 GB có nhiều ứng dụng Windows đang mở** là WSL tối đa
12 GB, swap 8 GB, autoMemoryReclaim `dropCache`. Đây là cấu hình đề xuất, không
đảm bảo hết OOM nếu tiến trình đang dùng vượt giới hạn. Script sau backup file
cũ và chỉ sửa ba giá trị, giữ các thiết lập khác; không tự dừng WSL. Script từ
chối preset để lại dưới 8 GB cho Windows. Giới hạn áp dụng chung cho mọi distro
WSL2, xem [Microsoft WSL settings](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).

Sau khi Ctrl+C dừng train và lưu công việc, chạy từ Ubuntu:

```bash
cd ~/train_embedding_server
git pull --ff-only
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w "$PWD/scripts/configure_wsl_memory.ps1")" -MemoryGB 12 -SwapGB 8
```

Thoát Docker Desktop nếu không dùng, lưu/dừng các tác vụ WSL khác, rồi chạy
`wsl.exe --shutdown` và mở lại Ubuntu. Lệnh này dừng tất cả distro WSL.
Trong Ubuntu vừa mở:

```bash
git pull --ff-only
conda activate d2
export PYTHON="$CONDA_PREFIX/bin/python"
export DATA_ROOT=/home/pot/sku_detection_project
export OUT_DIR=/home/pot/train_embedding/runs
export BATCH_SIZE=32 WORKERS=1 EVAL_WORKERS=0 PREFETCH_FACTOR=1
export FILE_CACHE_POLICY=drop-after-read
free -h
bash scripts/run_server_train.sh smoke && bash scripts/run_server_train.sh train_full
```

Một worker cho phép chuẩn bị batch trong lúc GPU xử lý batch trước; prefetch 1
giới hạn hàng đợi và eval vẫn 0 worker. Batch 32 tạo 64 view với `shelf_led`.
Chưa tăng batch 64 trước khi đo RAM/VRAM ở giai đoạn mở backbone.
`RAM_proc` là RSS của **tiến trình chính**, không cộng worker; `RAM_avl` là
`MemAvailable` của Linux, đã tính phần cache có thể thu hồi. Các cột hiện `-`
trên hệ điều hành không cung cấp `/proc`. Chỉ số Windows Task Manager và VRAM
không thay thế hai số này. Đo RAM Windows cùng lúc; nếu vẫn tăng tới gần cạn,
dừng và lấy `free -h`, `vmstat 1 5`, `ps -eo pid,comm,rss --sort=-rss | head -n 15`.

Đóng Docker Desktop nếu không dùng trong lúc train. Phân biệt RAM `used`, cache,
`available` trong `free -h`, swap và OOM trong kernel log; phần trăm RAM Windows
không đủ để kết luận Python bị OOM. Auto memory reclaim của WSL chỉ thu hồi cache,
không giải phóng dữ liệu Python/tensor còn được dùng. Không xả page cache liên tục
giữa batch. Giảm số epoch không giảm RAM đỉnh của batch và không thể suy hiệu quả
mô hình chỉ từ số bước cập nhật trên hai bộ dữ liệu khác nhau.

## Kết quả

Để xây gallery mới và `brand_index.pt` từ checkpoint đã chọn, dùng
`build_gallery_index.py`. Công cụ chỉ chạy inference, không cập nhật trọng số và
không sửa dữ liệu nguồn. Đầu vào là manifest reference đã duyệt với các trường
`path`, `sku`, `sha256`, `family_id`, `origin`, cùng brand map theo mã SKU.

```bash
python -B build_gallery_index.py \
  --checkpoint /path/to/best_model.pth \
  --references /path/to/approved_references.json \
  --brand-map /path/to/sku_brands.json \
  --query-manifest /path/to/held_out_queries.json \
  --output-dir /path/to/new_gallery_version \
  --device cpu --batch-size 16
```

Output phải là thư mục mới. Mặc định yêu cầu đủ SKU của checkpoint, kiểm tra SHA,
loại ảnh trùng cùng SKU và từ chối ảnh trùng khác nhãn/ảnh query hoặc nguồn chụp
đã khai báo trùng query. `--excluded-sha256` nhận JSON list hash lỗi đã biết.
Ảnh được copy sang tên ngắn theo SHA trong `gallery/<SKU>/`, giữ nguyên nguồn;
`--no-copy-images` chỉ tham chiếu đường dẫn ảnh đang có.

Bộ index gồm `embeddings.npy` float32 chuẩn hóa L2, `metadata.jsonl`,
`gallery_manifest.json` và `brand_index.pt`. File `.pt` **chỉ chứa** mapping
brand → tensor int64 chỉ số hàng tương ứng trong embeddings, không chứa trọng
số model. Luôn dùng nguyên bộ với đúng checkpoint và preprocessing ghi trong
manifest. Cosine không phải xác suất đã hiệu chỉnh.

Catalog/mapping trong bundle là snapshot thực nghiệm được suy ra từ checkpoint
và brand map, không tự thay thế catalog chính thức của app. Manifest đánh dấu
`experimental_requires_runtime_catalog_alignment`. Runtime cần đối chiếu phiên
bản model, catalog, mapping và preprocessing trước khi nhận bộ mới. Đổi từ
checkpoint 459 sang 472 SKU không được thực hiện chỉ bằng thay file `.pt`.
Giữ index, ảnh và manifest riêng tư ngoài Git; thư mục import `embedding_export_*`
và `verification/` được bỏ qua.

Mỗi run tạo một thư mục trong `runs/`.

| Tệp | Nội dung |
| --- | --- |
| `best_model.pth` | Checkpoint có Recall@1 macro cao nhất theo phạm vi validation đã chọn |
| `last_checkpoint.pth` | Trọng số và trạng thái train ở cuối epoch gần nhất để chạy tiếp |
| `class_mapping.json` | Mapping mã SKU và tên thư mục train sang chỉ số lớp |
| `metrics.json` | Độ phủ gallery, từng thành phần loss, Recall toàn tập và số crop được chấm trong các nhóm lookalike và ánh sáng |

Mỗi SKU được xếp hạng theo điểm cosine cao nhất trong các ảnh gallery của SKU đó. Recall macro cho các SKU có ảnh truy vấn trọng số bằng nhau. Khi gallery có ít hơn năm SKU, Recall@5 dùng toàn bộ số SKU hiện có. Vì `valid` được dùng để chọn checkpoint, muốn đo kết quả cuối cần một tập test độc lập.

## Đánh giá checkpoint theo brand

`evaluate_checkpoint.py` dùng kích thước ảnh trong checkpoint và dựng lại tập validation
theo tùy chọn đã lưu. Bảng `sku_brands.json` trong `--config-dir` cần bao phủ các SKU của
gallery đang chấm. Có thể truyền bảng khác bằng `--brand-map`.

Dùng `--gallery-dir $GalleryDir` khi chấm bộ ảnh tham chiếu khác trên cùng `valid`.

```powershell
python -u -B evaluate_checkpoint.py --checkpoint runs/sku_v1/best_model.pth --data-root $DataRoot --config-dir $ConfigDir --device cuda --workers 4
```

`brand_eval.json` được tạo cạnh checkpoint. Báo cáo so sánh Recall toàn gallery
và Recall trong cùng brand, liệt kê điểm theo brand, nhóm lookalike và các cặp
item code còn nhầm. Phép đo cùng brand lấy brand theo `item_code` thật để đánh giá
riêng model embedding. Ba folder dữ liệu được đọc tại chỗ.
