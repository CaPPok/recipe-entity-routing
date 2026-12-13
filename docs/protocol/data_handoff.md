# Bàn giao dữ liệu, EDA và tiền xử lý

**Evaluating Adaptive Routing for Recipe Entity Extraction**

Ngày 10/12/2026. B đã kiểm tra release `0c1f18acee6a7e6b43e8` trên Python 3.14.6. Sáu shard trùng từng byte với bản tham chiếu `65b0423badca8d5162a2` của A. [Biên bản B0](b0_acceptance.md). Xem [manifest cục bộ](../../data/processed/0c1f18acee6a7e6b43e8/manifest.json), [hợp đồng dữ liệu](data_contract.md) và [lệnh tái lập](../../README.md#7-running-the-project).

| Khóa | Giá trị |
| --- | --- |
| SHA-256 manifest | `cf02a684c12c9e2a82bb072d49f919664eb9af0bb5944311ba1d701eef4c1521` |
| SHA-256 split | `00a0339d4295332f0252cca32ceeabcb1ea02c34f5fd2f62bf93184d6378daed` |
| Phiên bản schema | 1.0 |
| Seed split | 42 |
| Commit nền của repo | `1591b52178168c9271477fe84ebb385dc6b0dc3e` khi chạy encode. Chữ ký `src/data` không đổi. |

## Kết quả đã kiểm tra

| Tập | Recipe | Câu và text window | Cặp KA | Gold được kiểm tra chiếu BIO |
| --- | ---: | ---: | ---: | ---: |
| Train | 300 | 1.634 | 16.340 | 6.562 / 6.579 span mỗi view |
| Validation | 100 | 549 | 5.490 | 2.174 / 2.182 span mỗi view |
| Test | 100 | 554 | 5.540 | Chờ lượt đánh giá đã khóa |

Audit giữ cả 500 recipe, với 10.962 annotation gốc. Không có trùng ID, hash văn bản chuẩn hóa hoặc nhóm duplicate giữa các partition. 37 cặp trùng tên món đã được xét theo nội dung. Tất cả đều dưới ngưỡng Jaccard 0,70. Audit dùng phương pháp so khớp đã nêu và vẫn có thể bỏ sót các công thức diễn đạt lại. [Audit split](../../data/audit/leakage_report.json), [quyết định duplicate](../../data/audit/duplicate_audit.csv).

Train có trung bình 2,90 loại/câu, p95 là 5 và 12 câu không có loại nào. Với thông tin gold và fallback top-1, số truy vấn theo loại giảm từ 16.340 xuống 4.745 (70,96%). Đây là phép đếm truy vấn lý tưởng. Recall của router và latency end-to-end cần được đo. `ACTION_BY_TOOL` có 9 span trong 8 câu train, nên cần đọc recall theo support. Train p95 là 20 subwords và max là 37, thấp hơn ngân sách text 113 token ở cấu hình max length 128. [EDA train](../../outputs/eda/train/summary.json), [tần suất type](../../outputs/eda/train/entity_type_counts.csv), [hard cases](../../outputs/eda/train/hard_case_definitions.md).

Mỗi view BIO có 17 span train và 8 span validation không thể khôi phục chính xác vì biên rơi trong token hoặc chạm whitespace. Pipeline mask các token bị ảnh hưởng, giữ nguyên annotation gốc cho đánh giá và vẫn dùng sự hiện diện của type làm target router. Ở train và validation, mọi span còn lại đều khớp khi tái dựng từ BIO. [Bảng coverage](../../data/audit/coverage_by_type.csv), [spot check](../../data/audit/sample_review.md).

**Bằng chứng lịch sử của A.** Báo cáo rebuild 14 tệp ghi release `3905b4e1f0fbdf63e175`. Kết quả B0 được lưu riêng. 10 test đã đạt. Ba notebook đã chạy từ đầu đến cuối trên kernel Jupyter. Dựng lại trên working copy sạch với cùng snapshot và môi trường Python cho kết quả trùng checksum trên 14 tệp đối chiếu. Lệnh tải Gold, tokenizer và byte range Silver cũng đã chạy trong thư mục tạm trống. [Smoke CPU](../../data/audit/data_smoke.json), [kiểm tra notebook](../../data/audit/notebook_verification.json), [checksum lần dựng lại](../../data/audit/rebuild_verification.json).

## Đối chiếu đặc tả CO3133

| Mục trong đề | Bằng chứng của A | Phần việc tiếp theo của nhóm |
| --- | --- | --- |
| Step 1, trang 1 — nguồn, điều kiện dùng, quy mô, nhãn, ví dụ, mất cân bằng và nhiễu | Inventory có revision, license, nguồn gốc annotation và checksum. Notebook có số liệu thật. Báo cáo ghi rõ độ hiếm, annotation có biên lệch và giới hạn của dữ liệu tiếng Anh. | B dùng bằng chứng type sparsity cùng nghiên cứu liên quan để chốt giả thuyết đo được. |
| Step 2, trang 2 — chia dữ liệu liên quan và preprocessing | Split theo recipe/nhóm duplicate, train-only priors, offsets bất biến, kiểm tra overlap và checksum. | B chọn model, checkpoint, ngưỡng và hyperparameter trên validation. |
| Step 3–4, trang 2 — metric, đối chứng, difficult cases và khả năng tổng quát | Bộ fixture exact span, định nghĩa difficult cases từ train, gold gốc và API đọc giữ vòng đời test. | B triển khai scorer, benchmark, ablation và test đã khóa. |
| Step 5, trang 3 — tái lập và kiểm tra dữ liệu | CLI, config, notebooks, manifest, test và smoke CPU. Ba loader đã chạy 64 records/view. | B kiểm tra loss, checkpoint, huấn luyện và tái lập metric. |
| Step 6, trang 3 — báo cáo tiếng Anh LNCS | [Bản thảo Dataset và Preprocessing](../../reports/lncs/dataset_and_preprocessing.tex) cùng [tài liệu tham khảo](../../reports/lncs/dataset_sources.bib). Số liệu có đường dẫn đến artifact nguồn. | Ghép với bài viết chính và kiểm tra bản PDF LNCS cuối. Nhóm rà soát và khai báo việc dùng AI theo quy định học phần. |

Đã đọc bản đặc tả cục bộ `HK261_DL_BTL.pdf` gồm 5 trang, SHA-256 `433120bee838f28fb2cc0d559eb73c69ad1fd9a0d745661bf6f5a15e0bd07f69`.

## Đối chiếu Google Docs và PLANNING.md

- S1-02–04 và mục 13. Đã audit Gold và chạy EDA. Mẫu Silver gồm 10.000 dòng hợp lệ, lấy bằng seed 42 trong 27.186 dòng hoàn chỉnh đầu của snapshot byte-range. Toàn mẫu thuộc nhóm Gathered. Có 60 cặp ứng viên trùng/gần trùng với Gold gồm 36 train, 11 validation và 13 test. Silver chỉ phục vụ thống kê cấp recipe vì release lưu danh sách cụm từ thiếu offsets và hai bộ cùng gốc RecipeNLG. ERFG có kho công khai nhưng điều khoản sử dụng lại chưa xác nhận. Release chính là Gold-only. [Silver sample](../../outputs/eda/train/silver_sample.json), [cặp ứng viên](../../outputs/eda/train/silver_gold_overlap.csv), [inventory](../../data/audit/dataset_inventory.md).
- S2-01–02 và mục 13.1. Đã cố định split 300/100/100. Cả joint BIO, KA BIO và multi-hot router dùng cùng câu nguồn. Định nghĩa prompt BERT là lựa chọn thực hiện của dự án và đã được ghim theo nội dung. Loader dùng test lock khi B mở đánh giá.
- S5-01 và mục 14. Hai notebook EDA và một notebook walkthrough gọi CLI hoặc đọc artifact đã tạo. README và contract có cách chạy và cấu trúc dữ liệu bàn giao.
- S6-01 và mục 10. Phần Dataset, EDA và Preprocessing đã có bản thảo. Theo phân công mới trong PLANNING.md, training setup, E1/E2, evaluator và kết quả thí nghiệm thuộc B, dù bảng phân vai trong Google Docs cũ giao một số mục này cho A.

B0 đã kiểm tra ba kiểu batch, prompt và tính toàn vẹn release. B1 cần chốt quy tắc giải mã và kiểm tra evaluator. Chưa có khóa test chung. Kết quả ở đây phục vụ release dữ liệu và chưa chốt quyết định go/no-go mô hình. [Google Docs của nhóm](https://docs.google.com/document/d/1SlAl12uxgHstm3xe7WVR3Mv6IdsuonRYbK_bRESExao/edit), [PLANNING.md](../../PLANNING.md).

## Bổ sung ERFG và notebook

Hai archive ERFG đã được tải từ commit công khai đã ghim và được audit cục bộ. Có đủ 300 recipe với tệp BIO và tệp flow tương ứng. Bảy dòng token khác cấu trúc ở r-200 có log riêng. Pipeline huấn luyện dùng release Gold-only, còn ERFG hiện phục vụ minh họa schema và thống kê. [Inventory ERFG](../../data/audit/erfg_inventory.json), [dòng token cần rà](../../data/audit/erfg_list_issues.csv).

Thứ tự notebook đi từ [nguồn và chia tập](../../notebooks/eda/01_dataset_overview.ipynb) qua [EDA train](../../notebooks/eda/02_router_feasibility.ipynb) rồi đến [offset, nhãn và batch](../../notebooks/demos/03_preprocessing_walkthrough.ipynb). Mỗi notebook lưu kết quả hiển thị và cho phép chạy lại các script của bước tương ứng bằng `REBUILD = True`.
