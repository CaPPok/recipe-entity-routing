# B0 · Nghiệm thu môi trường và dữ liệu

**Evaluating Adaptive Routing for Recipe Entity Extraction**

Ngày 10/12/2026, Windows, nhánh `main`, HEAD `1591b52178168c9271477fe84ebb385dc6b0dc3e`.
Trước B0, `requirements.txt` đã được bỏ ràng buộc phiên bản. Giữ chính sách đó và thêm
`transformers` cho kiểm tra BERT. Các số phiên bản bên dưới ghi lại lần chạy thực tế.

## Môi trường

| Thành phần | Phiên bản hoặc thiết bị |
| --- | --- |
| Python trong `.venv` | 3.14.6 x64, pip 26.3 |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8.151 MiB, compute capability 12.0 |
| Driver, CUDA runtime, cuDNN | 573.13, 12.8, 91900 theo PyTorch |
| torch, transformers, tokenizers | 2.11.0+cu128, 5.17.0, 0.23.3 |
| PyYAML, NumPy, Matplotlib | 6.0.4, 2.5.5, 3.11.2 |
| pytest, nbclient, ipykernel | 9.2.0, 0.11.0, 7.4.0 |

Môi trường sẵn có dùng torch 2.15.0+cpu. PyPI và máy chủ PyTorch không phân giải được DNS
trong phiên này. Đã dùng wheel Windows CPython 3.14 từ cache pip cục bộ. Lệnh cài đặt
thực tế dùng thư mục wheel tạm, đã dọn sau khi cài. Xem [README](../../README.md#7-running-the-project)
để cài trực tuyến trên máy khác.

```powershell
git status --short --branch
git rev-parse HEAD
git diff --stat
git ls-files --eol
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.free --format=csv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --no-index --find-links .b0-wheelhouse --disable-pip-version-check --no-compile .\.b0-wheelhouse\torch-2.11.0+cu128-cp314-cp314-win_amd64.whl -r requirements.txt -q
& $py -m pip check
& $py -m scripts.prepare_data --config configs/data.yaml --stage encode
& $py -m pytest -q tests/data
& $py -m scripts.validate_data --config configs/data.yaml --smoke-size 64 --output-dir outputs/acceptance/b0
& $py -m scripts.check_cuda --output outputs/acceptance/b0/cuda-py314.json
```

## Kiểm tra release

Git trước đó chuyển LF sang CRLF khi checkout. Đã đối chiếu từng tệp với index trước khi
khôi phục byte LF. `.gitattributes` đặt LF cho văn bản và giữ nguyên byte snapshot raw.
`verified_split()` đã qua. Không sửa chữ ký, `src/data`, cấu hình, split, nhãn, vocabulary,
prompt hoặc quy tắc phân cửa sổ.

Lần đầu có 9 test đạt và 1 test tích hợp thất bại. Loader từ chối release A do phiên bản
thư viện tokenizers 0.23.3 khác 0.22.2. Chạy riêng bước encode của A tạo release B0.
Kiểm tra SHA-256 trực tiếp trên cả sáu shard cho thấy chúng giống hệt bản A.
Hai manifest chỉ khác `base_git_commit`, `python_version`, `tokenizers_version` và `release_id`.
Không tái chia tập. Không dùng nhãn test để phân tích hay chọn cấu hình.

| Mục | Giá trị |
| --- | --- |
| Release A | `65b0423badca8d5162a2` |
| SHA-256 manifest A | `4b128979b00346d7ea684a56aaec607311752244235bfd556833aab670780724` |
| Release B0 | `0c1f18acee6a7e6b43e8` |
| SHA-256 manifest B0 | `cf02a684c12c9e2a82bb072d49f919664eb9af0bb5944311ba1d701eef4c1521` |
| SHA-256 split | `00a0339d4295332f0252cca32ceeabcb1ea02c34f5fd2f62bf93184d6378daed` |
| SHA-256 src/data | `b6b5644409bc1b2eb33295f62a5d14427a3e272c481f63a6135ebe56a9a7ff99` |
| SHA-256 tokenizer.json | `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| SHA-256 prompts | `b488a7598cb4cafe3d62d80221ac00f74efcc04d017e1587178f6cfad9f66431` |

## Kết quả

- `pip check` không phát hiện xung đột. Cả 10 test dữ liệu đạt. Hai lệnh đọc test inputs và test gold qua loader khi thiếu lock đều bị chặn trước bước đọc shard.
- [Smoke dữ liệu](../../outputs/acceptance/b0/data_smoke.json) đã kiểm tra 64 mẫu train mỗi view, batch 8, và tái dựng 10 câu train. Joint, KA và router có lần lượt 1.634, 16.340, 1.634 mẫu train và 549, 5.490, 549 mẫu validation.
- [Smoke GPU](../../outputs/acceptance/b0/cuda-py314.json) đã kiểm tra phép nhân ma trận và BERT-base khởi tạo ngẫu nhiên, 21 nhãn, đầu vào tổng hợp 2 × 128. FP32 và AMP BF16 đều có loss hữu hạn, gradient khác 0 và hữu hạn ở encoder và classifier. Peak allocated lần lượt là 857,97 và 853,84 MiB. Không có bước optimizer, không tải checkpoint. Các số này chỉ áp dụng cho smoke.
- Notebook 03 dùng báo cáo B0 riêng và hiển thị đúng release. Với vòng lặp mặc định trên Windows, các ô chạy hết nhưng tiến trình nbclient trả mã lỗi khi thoát. Chạy lại với selector event loop trên Python 3.14.6 trả mã 0. Thiết lập này chỉ áp dụng cho tiến trình kiểm tra. API đặt policy đã bị đánh dấu deprecated.

```powershell
& $py -c "import asyncio, nbformat; from pathlib import Path; from nbclient import NotebookClient; asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()); nb=nbformat.read(next(Path('notebooks/demos').glob('03*.ipynb')), as_version=4); nbformat.validate(nb); run=NotebookClient(nb, timeout=150, kernel_name='python3').execute(); assert all(c.execution_count for c in run.cells if c.cell_type=='code'); print(run.cells[-2].outputs[-1].text)"
```

## Quản lý dữ liệu và điều kiện sang B1

HEAD theo dõi 11 tệp raw, 5 interim và 22 processed, không tính `.gitkeep`.
Trong đó có ba bản test gold, ngoài dữ liệu nguồn và interim. Khóa loader không ngăn
đọc trực tiếp từ Git. Quy tắc ignore bảo vệ những bản sinh mới. Release B0 được tạo tại máy,
nên checkout mới cần chạy bước encode và đối chiếu lại trước khi sử dụng.

Đề xuất nhóm kiểm tra quyền phân phối, giữ kho hạn chế truy cập, chỉ phát hành code,
manifest đã rà soát và hướng dẫn tải. Chuyển dữ liệu và gold sang nơi lưu trữ có phân quyền
trước khi gỡ theo dõi trong một thay đổi được nhóm duyệt. Gỡ theo dõi không xóa lịch sử.
Không xóa snapshot, sửa lịch sử hay push trong B0.

B1 có thể bắt đầu với evaluator và decoder trên fixture, train và validation. Giữ nguyên
gold không biểu diễn được bằng BIO trong mẫu số. Mọi thay đổi release phải được kiểm tra lại.
Khóa test chung và việc chọn checkpoint nằm ở các phase sau.
