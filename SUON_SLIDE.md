# Sườn slide báo cáo IMRaD — Nhóm 14, Hệ thống thông minh

**Nguồn số liệu:** `BaoCao_IMRaD_CLIP.md`. **Yêu cầu:** `yeucau.txt`. **Mẫu trình bày:** bìa và mục lục của bộ slide ConVIRT.

**Thời lượng theo đề: slot 15 phút = 10 phút slide + 5 phút demo và Q&A.** **15 slide**: bìa, mục lục và 13 slide nội dung.

| Người | Slide | Phần | Phút |
|---|---|---|---|
| **Nha** | 1–6 | Bối cảnh, phương pháp kiểm chứng, kết quả CH1 | 3,40 |
| **Toại** | 7–10 | Ngoại lệ của CH1, toàn bộ CH2 (gồm thiết kế 2×2) | 3,25 |
| **Nguyệt** | 11–15 | CH3: động cơ, phương pháp, kết quả, kết luận | 3,35 |
| *Nguyệt* | *demo* | *Hai mô hình cạnh nhau + Q&A* | *5,00* |

**Câu chuyển:** Nha → Toại cuối slide 6 (*"Năm mươi chín trên sáu mươi chín ô khớp. Ô không khớp và phần kiểm thuật toán là của Toại."*); Toại → Nguyệt cuối slide 10 (*"Trọng số tốt không tự bảo vệ được mình. Cách giữ nó là phần của Nguyệt."*).

## Cách đọc file này

Mỗi slide có ba phần, **không trộn lẫn**:

- **Chữ trên slide** — đúng những gì khán giả đọc được. Chép thẳng vào PowerPoint, không sửa thành câu văn.
- **Biểu đồ** — hình chính của slide: loại biểu đồ, trục, nhãn, chỗ tô đậm. Mỗi slide **một** hình.
- **Lời nói** — những gì người trình bày nói thêm. Mọi câu kiểu "điểm cần nhấn", "nói trước rằng…" nằm ở đây, **không** lên slide.

## Năm luật của bộ slide này

1. **Không mô tả lại bài báo gốc.** Đề ghi rõ nhóm nào làm vậy "sẽ bị điểm rất thấp". Mỗi slide trả lời *nhóm đã làm gì, ra số bao nhiêu*. Cơ chế CLIP chỉ xuất hiện ở slide 8, đủ để hiểu bốn công tắc.
2. **Biểu đồ trước, bảng sau.** Chỉ giữ bảng khi nó hơn hẳn biểu đồ (bảng bốn công tắc ở slide 8, ma trận 2×2 ở slide 10). Bảng trên slide **tối đa 4 dòng**; bảng dài để slide dự phòng.
3. **Mỗi so sánh với bài báo phải thấy được cả ba: số của nhóm, số của bài báo, chênh.** Trên biểu đồ thì là hai ký hiệu và khoảng cách giữa chúng.
4. **Tối đa 6 dòng chữ một slide**, mỗi dòng ngắn. Số quan trọng để **cỡ lớn**, không nhét vào câu.
5. **Mỗi con số ghi kèm mô hình, tập và thước đo.** Không đặt AUC cạnh top-1 mà không nói rõ; không đặt 63,32 của ViT-B/32 cạnh 76,2 của ViT-L/14@336px.

## Hình: 13 hình trên slide chính + 8 hình ở slide dự phòng

Tám hình của slide dự phòng (`fig10_loss_muc3` · `fig13_fewshot` · `fig17_wiseft` · `fig23_tuong_phan_clip` · `fig32_he_chon_so_clip_goc` · `fig12_co_mo_hinh` · `fig6_imagenet_prompt` · `fig9_phu_dinh`) **đều đã vẽ sẵn** — xem bảng D1–D17 ở cuối file.

| Slide | Hình | Tình trạng |
|---|---|---|
| 3 · 12 | `fig1_quy_trinh_tai_lap_clip` · `fig33_pipeline_he_chon` | có sẵn |
| **4** | `fig40_bon_lop_kiem_chung` — bốn lớp kiểm chứng + lỗi từng lớp bắt được | **vẽ 11/12** |
| 5 · 6 · 9 · 13 · 14 | `fig11_muc1_so_paper` · `fig35_tai_lap_so_paper` *(chỉ dùng ô 3)* · `fig14_muc3_ketqua` · `fig31_danh_doi_clip` · `fig34_vi_sao_tung_thanh_phan` | có sẵn |
| **15** | — | slide kết luận **để chữ**; `fig32_he_chon_so_clip_goc` chuyển xuống **D14** |
| **7** | `fig36_mnist_bien_the` — cột 10 cách đo MNIST + vạch 88,3 | **vẽ 7/12** |
| **10** | `fig37_matran_2x2` — ma trận 2×2 tô màu theo điểm, **cộng ảnh thứ hai `fig10_loss_muc3`** | **vẽ 7/12** |
| **11** | `fig38_vi_sao_cai_tien` — hai hạn chế kéo ngược nhau | **vẽ 7/12** |
| **8** | `fig39_pipeline_clip` — pipeline CLIP + bốn công tắc | **vẽ 7/12** |

Năm hình cuối vẽ bằng `figures/make_figures.py` (`fig36_mnist_bien_the()`, `fig37_matran_2x2()`, `fig38_vi_sao_cai_tien()`, `fig39_pipeline_clip()`, `fig40_bon_lop_kiem_chung()`), cùng phông và cùng bảng màu với các hình kia; số đọc thẳng từ `clip_repro/results/mnist_diag.jsonl`, `convirt_repro/results/iu_exp_rsna1.jsonl` và `convirt_repro/results/wiseft_seeds_clipft_b16.md`. Riêng `fig39_pipeline_clip` và `fig40_bon_lop_kiem_chung` là sơ đồ, không có số đo mới — nội dung `fig40` lấy từ mục 2.4 của báo cáo.

`fig23_tuong_phan_clip` (ma trận N×N và loss đối xứng) **chuyển xuống slide dự phòng D11** — mở khi bị hỏi kỹ về loss, vì slide 8 nay đã có pipeline đầy đủ.

---

# PHẦN 1 — NHA: đặt vấn đề, phương pháp và CH1 (slide 1–6)

## Slide 1. Bìa · Nha · 0,30 phút

**Theo đúng mẫu bìa ConVIRT của nhóm:** tên bài báo tiếng Anh cỡ lớn ở giữa, dòng tác giả + arXiv nhỏ bên dưới có gạch ngang trên dưới, danh sách thành viên ở góc dưới, một ảnh bên phải.

**Chữ trên slide:**

> *Learning Transferable Visual Models From Natural Language Supervision*
>
> Radford, Kim, Hallacy, Ramesh, Goh, Agarwal và cộng sự (OpenAI), arXiv 2103.00020 (02/2021).
>
> **Tái lập CLIP ở quy mô tài nguyên hạn chế** — đánh giá lại trọng số công bố, kiểm chứng các giản lược so với ConVIRT, và một hệ tinh chỉnh giữ được năng lực gốc

**Thành viên nhóm 14**

| Họ tên | MSSV |
|---|---|
| Huỳnh Thuý Minh Nguyệt | — |
| Nguyễn Thị Quỳnh Nha | — |
| Trần Công Toại | — |

Dòng cuối, chữ nhỏ: **link GitHub** của repo nộp bài.

**Ảnh:** bìa ConVIRT dùng một ảnh X-quang. Bìa này dùng **một ảnh X-quang đặt cạnh một ảnh thường** (lấy từ `fig28_mau_du_lieu`) — vì luận điểm của báo cáo là một mô hình làm được cả hai. Ảnh thật nên chỉ dán vào slide, **không commit** (`.gitignore` đang chặn).

> **Lời nói (~18 giây):** "Em chào thầy và các bạn. Nhóm mười bốn báo cáo bài CLIP của OpenAI, năm hai nghìn không trăm hai mươi mốt — bài này chính là bài tự nhận mình là bản giản lược của ConVIRT mà nhóm đã trình bày buổi trước. Đề tài của nhóm là tái lập CLIP ở quy mô tài nguyên hạn chế. Nhóm gồm ba thành viên, mã nguồn ở đường dẫn GitHub cuối slide."

---

## Slide 2. Table of Contents · Nha · 0,25 phút

**Theo đúng mẫu mục lục ConVIRT:** tiêu đề **Table of Contents** cỡ lớn bên phải, các mục đánh số **01, 02, 03…** xếp **hai cột**, mỗi mục một cụm chữ **nghiêng** ngắn, có gạch đứt dưới mỗi dòng.

**Chữ trên slide — cột trái:**

| | |
|---|---|
| **01** | *Bối cảnh — ba rào cản, ba mức tái lập* |
| **02** | *Phương pháp — bốn lớp kiểm chứng cài đặt* |
| **03** | *CH1 · Kết quả — trọng số công bố so với bài báo* |
| **04** | *CH1 · Ngoại lệ — ô MNIST không khớp* |

**Chữ trên slide — cột phải:**

| | |
|---|---|
| **05** | *CH2 · Phương pháp — bốn công tắc trên 3.426 cặp* |
| **06** | *CH2 · Kết quả — kiến trúc hay công thức?* |
| **07** | *CH3 — hệ cải tiến của nhóm* |
| **08** | *Kết luận, đóng góp, hạn chế và demo* |

Tám mục bám **ba câu hỏi nghiên cứu**: 01–02 là nền chung, **CH1** là 03–04, **CH2** là 05–06, **CH3** là 07, và 08 khép lại cả ba. Ranh giới người nói **lệch một mục** so với ranh giới câu hỏi: Nha nói 01–03, Toại nói 04–06 (mục 04 vẫn thuộc CH1), Nguyệt nói 07–08. Nếu muốn, ghi tên người bằng chữ nhỏ cuối mỗi dòng; bỏ đi thì giống bản ConVIRT hoàn toàn.

**Biểu đồ:** không có — giữ nền và kiểu gạch đứt y hệt slide mục lục của bản ConVIRT.

> **Lời nói (~15 giây):** "Tám mục, bám ba câu hỏi. Hai mục đầu là nền: ba rào cản khiến bài báo này không tái lập được theo cách thường, và cách nhóm tự kiểm cài đặt. Mục ba và bốn trả lời câu một. Mục năm, sáu là câu hai. Mục bảy là câu ba — cải tiến của nhóm. Mục tám khép lại cả ba, rồi tới demo."

---

## Slide 3. Bối cảnh — ba rào cản, nên nhóm chia thành ba mức · Nha · 0,80 phút

**Chữ trên slide:**

> ### Bài báo này không tái lập được theo cách thông thường
>
> - **WIT 400 triệu cặp** — không công bố
> - **`openai/CLIP`** — chỉ có mã để **chạy** mô hình, không có mã để **huấn luyện**
> - **592 V100 × 18 ngày** — nhóm có 1 CPU + 1 GPU cá nhân
>
> ### → Tách thành ba mức
>
> | | | |
> |---|---|---|
> | **Mức 1** — đánh giá lại trọng số chính thức | CH1 | ✅ 9/9 mô hình |
> | **Mức 2** — huấn luyện CLIP thu nhỏ | — | ❌ cố ý bỏ |
> | **Mức 3** — biến giản lược thành công tắc | CH2 | ✅ 17 mô hình |
>
> *Bỏ mức 2: ResNet-50 trên 15 triệu ảnh YFCC chỉ đạt **31,3%** — con số thấp không phân biệt được "phương pháp sai" với "dữ liệu chưa đủ".*

**Biểu đồ:** `fig1_quy_trinh_tai_lap_clip`

![fig1_quy_trinh_tai_lap_clip](figures/fig1_quy_trinh_tai_lap_clip.png) — **ba làn ngang: Mức 1 · Mức 3 · Cải tiến**, mỗi làn đọc từ trái sang theo ba cột **Dữ liệu → Huấn luyện → Đánh giá**. **Trên hình không có làn mức 2** — đúng với việc nhóm bỏ nó, nên khi nói tới mức 2 thì chỉ vào bảng, đừng chỉ vào hình. Hộp **nét đứt xám** là phần nhóm không tự chạy: WIT 400 triệu cặp và 592 V100 × 18 ngày.

> **Lời nói (~54 giây):** "Xin nói ngay điều kiện: bài báo này không tái lập được theo cách thông thường. Tập dữ liệu bốn trăm triệu cặp không được công bố. Kho mã của OpenAI chỉ có phần chạy mô hình, không có mã huấn luyện. Chi phí gốc là năm trăm chín mươi hai GPU mười tám ngày; nhóm có một CPU và một GPU cá nhân. Đây là tiền đề của đề tài chứ không phải lý do dừng, nên nhóm đổi câu hỏi: phần nào kiểm được bằng tài nguyên thật. Mức một kiểm kết quả đã công bố, chạy đủ chín trên chín mô hình. Mức ba kiểm thuật toán, mười bảy mô hình. Mức hai nhóm cố ý không làm, và đây là quyết định phương pháp chứ không phải thiếu máy: chính bài báo cho thấy ResNet-50 trên mười lăm triệu ảnh chỉ được ba mươi mốt phần trăm, mà một con số thấp như vậy không phân biệt được phương pháp sai với dữ liệu chưa đủ."

---

## Slide 4. Phương pháp — bốn lớp kiểm chứng trước khi tin số · Nha · 0,70 phút

**Chữ trên slide:**

> ### Nhóm viết lại quy trình đánh giá, nên phải tự kiểm bốn lớp
>
> - So embedding với thư viện — lệch **< 10⁻⁵**
> - Lỗi `transformers` 5.x — phải lấy đúng trường `pooler_output`
> - Ghép nhãn **theo tên**, không theo vị trí — bắt 3 lỗi dữ liệu
> - Chạy thử 512 ảnh trước khi chạy 50.000
>
> **Oxford Pets: ghép theo vị trí chỉ đúng 4/37 lớp**
>
> **QuickGELU: chạy lại đúng cấu hình đổi 8,4 điểm — số ô khớp từ 16/30 lên 22/30**

**Biểu đồ:** `fig40_bon_lop_kiem_chung`

![fig40_bon_lop_kiem_chung](figures/fig40_bon_lop_kiem_chung.png) — **bốn lớp xếp chồng, đọc từ trái sang**: ô cam bên trái là lớp kiểm chứng ①–④, ô bên phải là thứ nó bắt được. Hai lớp ②③ có **viền đỏ và nhãn “hỏng âm thầm”** — lỗi không ném ra exception, chỉ làm con số sai đi. Dải đỏ dưới cùng là lỗi QuickGELU của chính nhóm: đổi 8,4 điểm, 16/30 → 22/30.

*(`fig19_kiem_chung` **không dùng ở đây** — nó vẽ Δ = nhóm − paper cho các mốc so sánh của ConVIRT, không liên quan bốn lớp tự kiểm này.)*

> **Lời nói (~42 giây):** "Nhóm không dùng mã đánh giá có sẵn mà cài lại từ mô tả của bài báo, nếu không thì việc khớp số chẳng nói lên điều gì. Nhưng khớp số chỉ có giá trị nếu loại được khả năng khớp nhờ may, nên có bốn lớp tự kiểm: so embedding tự tính với thư viện, kiểm đúng trường dữ liệu mà thư viện trả về, ghép nhãn theo tên chứ không theo vị trí, và chạy thử vài trăm ảnh trước khi chạy hết. Điểm đáng nói là ba trong bốn lỗi tìm được không ném ra lỗi nào, chúng chỉ làm con số sai đi. Riêng việc dùng sai hàm kích hoạt đã đổi kết quả tám phẩy bốn điểm và nâng số ô khớp bài báo từ mười sáu lên hai mươi hai trên ba mươi."

---

## Slide 5. CH1 · Kết quả — 59 trên 69 ô lệch không quá 1 điểm · Nha · 0,75 phút

**Chữ trên slide:**

> # 59/69 ô so sánh lệch ≤ 1 điểm
> ## trên cả 9 mô hình của bài báo
>
> | Thử nghiệm | Nhóm | Bài báo |
> |---|---|---|
> | Zero-shot ImageNet val, B/32 | **63,32** | 63,2 |
> | Linear probe CIFAR-100, B/32 | 80,53 | 80,5 |
> | Độ bền ImageNet-R, L/14@336px | **89,0** | 88,9 |
> | Truy hồi Flickr30k văn bản R@1 | 87,6 | 88,0 |
>
> *Một **ô so sánh** = một mô hình, trên một tập, với một thước đo, mà **cả hai bên đều có số** — nhóm đếm được **78 ô** trên 9 mô hình; bỏ 9 ô MNIST (xét riêng, slide 6) còn 69.*
> ***Linear probe** = **đóng băng** CLIP, chỉ huấn luyện một lớp phân loại đặt lên trên đặc trưng của nó.*
>
> **Câu nhắc: 58,97 → 62,04 → 63,32 = +4,4 điểm**
> *(chỉ tên lớp → 1 mẫu câu → gộp 80 mẫu câu)*
>
> ***Câu nhắc** (prompt) = câu viết cho mỗi lớp để chấm, ví dụ “a photo of a dog.” — CLIP không có lớp đầu ra, nên **đổi câu là đổi kết quả**.*

**Biểu đồ:** `fig11_muc1_so_paper`

![fig11_muc1_so_paper](figures/fig11_muc1_so_paper.png) — **hai ô cạnh nhau: Zero-shot và Linear probe**, mỗi ô 8 tập xếp dọc. **Chấm cam đặc = nhóm, vòng rỗng đen = bài báo**, khoảng cách giữa hai ký hiệu chính là chênh, bên cạnh ghi sẵn số nhóm và độ chênh. **Hình không có vạch ±1 điểm, cũng không có biểu đồ câu nhắc chèn góc** — con số 59/69 và chặng câu nhắc đọc từ bảng trên slide (chặng này có hình riêng ở **ô 2 của `fig35`**).

> **Lời nói (~45 giây):** "Kết quả mức một: trên cả chín mô hình của bài báo, năm mươi chín trên sáu mươi chín ô lệch không quá một điểm. Mỗi ô là một mô hình, trên một tập, với một thước đo mà cả hai bên đều có số; nhóm đếm được bảy mươi tám ô, trong đó chín ô MNIST xét riêng. Trên hình là chấm cam gần như nằm trùng vòng rỗng của bài báo. Zero-shot ImageNet trên năm mươi nghìn ảnh, nhóm được sáu mươi ba phẩy ba hai, bài báo ghi sáu mươi ba phẩy hai. Linear probe — tức đóng băng CLIP rồi chỉ huấn luyện một lớp phân loại đặt lên trên — trên CIFAR một trăm khớp tới chữ số thập phân. Độ bền và truy hồi với mô hình lớn cũng đúng số. Còn chặng tăng nhờ cách viết câu nhắc, đọc ở bảng: chỉ tên lớp thì năm mươi tám phẩy chín bảy, thêm một mẫu câu lên sáu mươi hai, gộp tám mươi mẫu câu lên sáu mươi ba phẩy ba hai — đúng mức gần năm phần trăm mà bài báo mô tả."

---

## Slide 6. CH1 · Kết quả — mệnh đề mạnh nhất của bài báo tái lập sạch · Nha · 0,60 phút

**Chữ trên slide:**

> ### Độ bền trước dịch chuyển phân phối — ViT-L/14@336px
>
> | | ImageNet | ImageNet-R | Sketch | ImageNet-A |
> |---|---|---|---|---|
> | **CLIP (nhóm)** | 76,2 | **89,0** | **61,0** | **77,5** |
> | ResNet-101 có giám sát | 76,2 | 37,7 | 25,2 | 2,7 |
>
> **Cùng điểm ImageNet — giữ 117% / 80% / 102% so với 49% / 33% / 4%**
>
> *Không chạy được probe ImageNet (cần 140 GB, ổ còn 44 GB); kiểm bằng mốc ResNet-50 trên 6 tập — từng hiệu số khớp bài báo trong 1 điểm.*

**Biểu đồ:** **ô 3 của `fig35_tai_lap_so_paper`** (hình đó có ba ô, ô 3 là phần độ bền) — cột ghép, bốn nhóm **ImageNetV2 · ImageNet-R · ImageNet-Sketch · ImageNet-A**, mỗi nhóm cột cam CLIP và cột xám ResNet-101 có giám sát, thêm vạch đứt đen = số bài báo. **Hình không có nhóm ImageNet**, nên cặp cột đầu là ImageNetV2 **70,9 so với 64,3 — không bằng nhau**; chỗ 76,2 = 76,2 chỉ có trong bảng trên slide. Bốn nhóm doãng rộng dần từ trái sang phải.

> **Lời nói (~36 giây):** "Mệnh đề mạnh nhất của bài báo là độ bền khi ảnh đổi kiểu, và nó tái lập sạch. Trên ImageNet hai bên bằng nhau, cùng bảy mươi sáu phẩy hai — dòng đầu của bảng. Nhưng nhìn hình, sang tranh vẽ, tranh phác thảo và ảnh khó thì ResNet-101 rơi xuống ba mươi bảy, hai mươi lăm, và hai phẩy bảy, còn CLIP vẫn tám mươi chín, sáu mươi mốt, bảy mươi bảy. Nhóm không chạy được linear probe ImageNet vì thiếu dung lượng, nhưng kiểm được phần cốt lõi bằng mốc ResNet-50 trên sáu tập. Năm mươi chín trên sáu mươi chín ô khớp. Ô không khớp và phần kiểm thuật toán là của Toại."

---

# PHẦN 2 — TOẠI: ngoại lệ của CH1 và toàn bộ CH2 (slide 7–10)

## Slide 7. CH1 · Ngoại lệ — ô không khớp duy nhất, truy về phía bài báo · Toại · 0,75 phút

**Chữ trên slide:**

> ### MNIST thấp hơn bài báo ở 9/9 mô hình *(cấu hình mặc định)*, từ 3,7 đến 26,2 điểm
>
> # ViT-L/14@336px: nhóm 79,1 · tốt nhất 80,7 — bài báo 88,3
>
> Đã thử 11 cách đo:
>
> - 3 cách tiền xử lý → **cùng một số** · fp16 79,2
> - đổi cách phóng ảnh: nearest 70,8 · bilinear 78,2 · **lanczos 80,7**
> - đổi **bộ câu nhắc** → tụt còn 63,5
> - **OpenCLIP, cùng trọng số → 79,2**
>
> **88,3 không dùng lại được bằng trọng số đã công bố**

**Biểu đồ — `fig36_mnist_bien_the`:** cột ngang, **11 cách đo** (**80,72 lanczos** · 79,34 · 79,21 · 79,17 · **79,13 · 79,13** — hai cách trùng nhau · 78,20 · 77,11 · 70,77 · 70,28 · 63,50), thêm **một cột xanh đậm cho OpenCLIP 79,2** và **một vạch đứt đỏ ở 88,3** kẻ ngang toàn hình. Không cột nào chạm vạch — đó là toàn bộ thông điệp của slide. Cột lanczos đo bằng đường riêng `clip_repro/clip_toai`; hai đường khớp **12/12 ô chung, lệch 0,00**.

> **Lời nói (~45 giây):** "Ô không khớp là MNIST, và nhóm truy nó tới cùng. Ở cấu hình mặc định, MNIST thấp hơn bài báo ở cả chín trên chín mô hình. Vạch đứt đỏ là con số của bài báo, các cột là mười một cách đo nhóm đã thử. Điểm đáng nói: MNIST rất nhạy với cách phóng ảnh, vì ảnh hai mươi tám điểm ảnh phải phóng lên mười hai lần — chỉ đổi kiểu nội suy đã làm điểm đổi tới mười tám. Cột cao nhất là lanczos, tám mươi phẩy bảy, vẫn hụt bảy phẩy sáu. Cột xanh đậm là bảng độc lập của OpenCLIP trên cùng trọng số, cũng bảy mươi chín phẩy hai. Nhóm không nói bài báo sai: chính bài báo ghi các tập kiểm định đã dùng lúc phát triển, nên cấu hình cho tám mươi tám phẩy ba có thể đã chọn trên chính MNIST. Nhưng với người chỉ có trọng số công khai, đó là con số không dùng lại được."

---

## Slide 8. CH2 · Phương pháp — bốn chỗ giản lược thành bốn công tắc · Toại · 0,75 phút

**Chữ trên slide:**

> ### Mức 3 không so bằng lời — nó bật tắt từng thành phần trên cùng một tập
>
> | | ConVIRT | CLIP |
> |---|---|---|
> | Phép chiếu | phi tuyến | **tuyến tính** |
> | Nhiệt độ τ | cố định 0,1 | **học được** |
> | Trọng số λ | 0,75 | **0,5** |
> | Khởi tạo + tăng cường | có sẵn, nhiều phép | **từ đầu, chỉ cắt vuông** |
>
> **IU X-ray 3.426 cặp — nhỏ hơn WIT 117.000 lần**
> **batch 32 · 30 epoch · mọi ô như nhau · mức ngẫu nhiên: AUC 50, P@10 12,5**
>
> ***AUC**: 50 = đoán mò, 100 = xếp hạng hoàn hảo. **P@10**: gõ một câu, máy trả về 10 ảnh — bao nhiêu ảnh trong đó đúng.*

**Biểu đồ:** `fig39_pipeline_clip`

![fig39_pipeline_clip](figures/fig39_pipeline_clip.png) — **pipeline thuật toán CLIP**, hai tầng. Tầng A (huấn luyện): N ảnh → encoder ảnh và N câu → encoder văn bản → chiếu tuyến tính + chuẩn hoá L2 → ma trận N×N (đường chéo là cặp đúng) → loss hai chiều. Tầng B (chấm zero-shot): tên lớp → câu nhắc → encoder văn bản ra K vector câu, ảnh cần đoán → encoder ảnh ra 1 vector, so cosine → lớp điểm cao nhất. **Bốn công tắc ①②③④ đánh dấu ngay trên sơ đồ** đúng chỗ chúng nằm: phép chiếu, nhiệt độ τ, trọng số λ, khởi tạo + tăng cường. Hai công thức đặt nhỏ dưới sơ đồ:

$$s_{ij} = \frac{\mathbf{v}_i^\top \mathbf{u}_j}{\lVert\mathbf{v}_i\rVert\,\lVert\mathbf{u}_j\rVert}\cdot\frac{1}{\tau} \qquad \mathcal{L} = \lambda\,\mathcal{L}^{(v\to u)} + (1-\lambda)\,\mathcal{L}^{(u\to v)}$$

> **Lời nói (~45 giây):** "Câu hỏi hai: những thứ CLIP bỏ có thật sự thừa không? Nhóm không trả lời bằng lời mà biến từng chỗ giản lược thành một công tắc trong mã của mình, rồi bật tắt trên cùng một tập. Trên sơ đồ, bốn công tắc nằm ở bốn chỗ: phép chiếu phi tuyến thành tuyến tính, nhiệt độ cố định thành học được, trọng số hai chiều từ không bảy mươi lăm về một nửa, và bỏ khởi tạo sẵn cùng gần hết tăng cường ảnh. Dữ liệu là ba nghìn bốn trăm hai mươi sáu cặp ảnh X-quang và báo cáo, nhỏ hơn tập gốc của CLIP khoảng một trăm mười bảy nghìn lần. Mọi ô giữ nguyên batch và số epoch nên so trực tiếp được với nhau. Hai thước đo dùng suốt phần sau: AUC, trong đó năm mươi là đoán mò; và P@10, tức gõ một câu rồi xem trong mười ảnh máy trả về có mấy ảnh đúng."

---

## Slide 9. CH2 · Kết quả — mất quy mô thì mỗi chỗ giản lược đều làm tụt điểm · Toại · 0,75 phút

**Chữ trên slide:**

> ### Trên 3.426 cặp IU X-ray
>
> | | RSNA 1% | Văn bản→ảnh | ZS RSNA |
> |---|---|---|---|
> | ConVIRT mặc định | 82,4 ± 0,1 | 20,3 | 82,1 |
> | Gộp thay đổi, **giữ** khởi tạo sẵn | 71,2 ± **16,2** | 24,5 | 73,4 |
> | Kiểu CLIP + **từ đầu** | 61,1 | **12,5** | 55,8 |
>
> **Truy hồi rơi đúng về mức ngẫu nhiên 12,5 — mô hình không học được gì**
> **Độ lệch chuẩn 0,1 → 16,2: đặc trưng trở nên khó huấn luyện**
>
> *Chiều ngược lại: CLIP gốc với 400 triệu cặp web chỉ được zero-shot RSNA 35,1 — dưới mức ngẫu nhiên.*

**Biểu đồ:** `fig14_muc3_ketqua`

![fig14_muc3_ketqua](figures/fig14_muc3_ketqua.png) — **bốn ô, mỗi ô một thước đo** (RSNA linear 1% · truy hồi văn bản→ảnh · ZS RSNA · ZS CheXpert), **bảy thiết lập xếp dọc** từ “ConVIRT mặc định” tới “gộp tất cả, từ đầu” — bảng trên slide chỉ lấy 3 trong 7 hàng đó. Là **chấm tròn, không phải cột**: chấm xanh = ConVIRT, chấm cam = bật công tắc kiểu CLIP; **dải xám** = khoảng dao động của ConVIRT qua 3 seed; **vạch chấm dọc** = mức ngẫu nhiên (50 cho AUC, 12,5 cho P@10). **Hình không có thanh sai số** — độ lệch chuẩn đọc ở ô đầu, qua các **vòng rỗng của từng seed probe** trải rộng ra.

> **Lời nói (~45 giây):** "Kết quả: khi lấy đi bốn trăm triệu cặp, từng chỗ giản lược đều làm tụt điểm. Hàng trên là ConVIRT mặc định. Hàng gộp mọi thay đổi kiểu CLIP nhưng vẫn giữ trọng số khởi tạo sẵn thì không sụp, nhưng nhìn các vòng rỗng từng seed trải rộng hẳn ra ở ô đầu thì thấy độ lệch chuẩn nhảy từ không phẩy một lên mười sáu phẩy hai, nghĩa là đặc trưng trở nên khó huấn luyện. Hàng cuối là đúng công thức CLIP, huấn luyện từ đầu: chấm rơi đúng vạch chấm dọc, tức mức đoán ngẫu nhiên, mô hình không học được gì. Và chiều ngược lại cũng đáng nói: chính CLIP gốc với bốn trăm triệu cặp ảnh web chỉ được ba mươi lăm trên X-quang, dưới mức ngẫu nhiên. Quy mô web không thay được dữ liệu đúng miền."

---

## Slide 10. CH2 · Thí nghiệm bổ sung — chỗ tụt nằm ở công thức, không ở kiến trúc · Toại · 1,00 phút

**Chữ trên slide:**

> ### Thí nghiệm không có trong cả CLIP lẫn ConVIRT — dự đoán ghi trước khi chấm
>
> **RSNA 1%, huấn luyện từ đầu:**
>
> | | công thức ConVIRT | công thức CLIP |
> |---|---|---|
> | **kiến trúc ConVIRT** *(ResNet-50)* | 61,7 ± 7,2 | 61,1 ± 5,5 |
> | **kiến trúc CLIP** *(ViT-B)* | 60,2 ± 13,2 | **49,9 ± 3,9** |
>
> - Đổi **kiến trúc**: −1,5 điểm — nhỏ hơn chính độ lệch chuẩn
> - Đổi **công thức** trên kiến trúc CLIP: −10,3 → **ViT đói dữ liệu hơn ResNet**
> - Ô **+ trọng số OpenAI: 46,7 — thấp nhất bảng**, zero-shot 34,7 *(dự đoán của nhóm sai)*

**Biểu đồ — `fig37_matran_2x2`:** ma trận 2×2 tô màu theo điểm (xanh cao → đỏ thấp), bốn ô ghi số cỡ lớn, **ô dưới-phải đỏ đậm nhất**. **Bên phải, trong cùng hình đó**, là ô đối chứng **+ trọng số OpenAI: 46,7 ± 15,5** kèm ghi chú đỏ “thấp nhất bảng, zero-shot 34,7 — dưới ngẫu nhiên”. Hình loss **là một ảnh riêng, phải chèn thêm**: `fig10_loss_muc3` — đáy **3,3578 ở epoch 7** rồi leo lại lên **4,1017** ở epoch 30, có vạch mức ngẫu nhiên log 32 = 3,466.

> **Lời nói (~57 giây):** "Kết luận vừa rồi chỉ đúng với kiến trúc ảnh của ConVIRT, nên nhóm bổ sung ô còn thiếu: chạy đúng kiến trúc CLIP trên cùng ba nghìn bốn trăm cặp, thành thiết kế hai nhân hai. Thí nghiệm này không có trong cả hai bài báo, và dự đoán được ghi trước khi chấm. Đọc theo hàng: đổi kiến trúc gần như không đổi gì, chênh còn nhỏ hơn độ lệch chuẩn. Đọc theo cột: đổi công thức thì tụt, và trên kiến trúc CLIP tụt nặng hơn hẳn — ô đỏ dưới bên phải — nghĩa là ViT đói dữ liệu hơn ResNet, điều không có trong cả hai bài báo. Còn ô cuối, nạp trọng số OpenAI, thì dự đoán của nhóm sai: nó thấp nhất bảng, zero-shot ba mươi bốn, dưới mức đoán ngẫu nhiên. Hình loss bên cạnh cho biết vì sao: tốt nhất ở epoch bảy rồi leo lại lên tới cuối. Lịch ba mươi epoch trên dữ liệu nhỏ làm hỏng phần đã căn chỉnh sẵn nhanh hơn là học được cái mới. Trọng số tốt không tự bảo vệ được mình. Cách giữ nó là phần của Nguyệt."

---

# PHẦN 3 — NGUYỆT: CH3 và kết luận (slide 11–15)

## Slide 11. CH3 · Động cơ — hai hạn chế lộ ra, kéo ngược nhau · Nguyệt · 0,75 phút

**Chữ trên slide:**

> ### Hai hạn chế lộ ra khi tái lập — và chúng kéo ngược nhau
>
> # CLIP gốc đọc X-quang: 40,3 — **dưới** mức ngẫu nhiên 50
>
> # **Tinh chỉnh** thẳng: ảnh thường **84,9 → 24,0** (còn 28%)
>
> ***Tinh chỉnh** (fine-tune) = lấy CLIP đã huấn luyện xong, cho học thêm trên ảnh X-quang bằng **chính loss cũ**, **cập nhật toàn bộ trọng số** của cả hai nhánh. Không thêm lớp nào, không dùng nhãn lớp. Nó học miền mới bằng cách **ghi đè** lên cái đã biết — nên được cái này thì mất cái kia.*
>
> ### Vậy CLIP gốc thấp thế, nó hơn ConVIRT ở chỗ nào?
>
> | 400 triệu cặp web đem lại cho CLIP những gì | Số của nhóm đo |
> |---|---|
> | **Một** mô hình chấm **mọi tập chỉ bằng đổi câu**, không cần một nhãn nào | zero-shot ImageNet **63,3** (ViT-B/32) — đúng bằng bài báo |
> | **Bền** khi ảnh test khác ảnh đã học — tranh vẽ, phác thảo, ảnh chụp khó | ImageNet-A: nhóm đo **77,5**, ResNet-101 có giám sát chỉ **2,7** *(cùng 76,2 trên ImageNet gốc)* |
> | Khác biệt nằm ở **dữ liệu**, không ở kiến trúc | ConVIRT cùng kiểu hai encoder nhưng học trên X-quang → bản nhóm huấn luyện: ảnh thường ***không làm được***. Slide 10: đổi kiến trúc chỉ **−1,5 điểm** |
>
> **Câu hỏi 3: thêm miền X-quang mà KHÔNG mất cái phổ quát — được không?**

**Bố cục slide:** chia đôi — **nửa trên là hình**, nửa dưới là bảng “400 triệu cặp web đem lại cho CLIP những gì”. Đây là slide duy nhất vượt luật 4 (tối đa 6 dòng), vì bảng ba dòng trả lời một câu hỏi chắc chắn sẽ bật ra trong đầu người nghe khi họ thấy 40,3.

**Biểu đồ:** `fig38_vi_sao_cai_tien`

![fig38_vi_sao_cai_tien](figures/fig38_vi_sao_cai_tien.png) — hai bảng cạnh nhau, **không dùng mũi tên**: chênh lệch đọc bằng nhãn chữ và vạch mốc xám đặt ngang mức trước khi tinh chỉnh. Bảng trái: hai cột zero-shot của CLIP gốc nằm **dưới** vạch đứt đỏ “đoán ngẫu nhiên 50”. Bảng phải: hai cặp cột xám/màu — X-quang **lên** 40,3 → 80,3 (cột xanh), ảnh thường **tụt** 84,9 → 24,0 (cột đỏ). **Trên hình chỉ có giá trị thật của từng cột** — không số chênh, không phần trăm, không mũi tên; những thứ đó để người nói đọc ra, slide chỉ cần cho thấy hai chiều ngược nhau.

> **Lời nói (~45 giây):** "Phần của em bắt đầu từ hai hạn chế vừa lộ ra. CLIP gốc chấm X-quang được bốn mươi phẩy ba, dưới mức đoán ngẫu nhiên năm mươi — nó xếp hạng ngược. Tinh chỉnh thì X-quang lên tám mươi phẩy ba thật, nhưng ảnh thường tụt từ tám mươi tư phẩy chín xuống hai mươi tư, vì tinh chỉnh ghi đè lên chính trọng số đang giữ năng lực cũ. Xin nói rõ: CLIP không hơn ConVIRT ở kiến trúc — slide mười cho thấy đổi kiến trúc chỉ mất một phẩy năm điểm. Khác biệt ở dữ liệu. Bốn trăm triệu cặp web đem lại hai thứ trong bảng: một mô hình chấm mọi tập chỉ bằng đổi câu, và bền khi ảnh test khác ảnh đã học — bảy mươi bảy phẩy năm so với hai phẩy bảy. Nên câu hỏi ba: thêm X-quang mà không mất cái phổ quát, được không?"

---

## Slide 12. CH3 · Phương pháp — ba loss trong một lượt huấn luyện · Nguyệt · 0,65 phút

**Chữ trên slide:**

> ### Giữ nguyên công thức CLIP, thêm hai loss để **neo** mô hình lại
>
> $$\mathcal{L}_{\text{tổng}} = \mathcal{L}^{\text{X-quang}}_{\text{CLIP}} + 100\cdot\mathcal{L}_{\text{distill}} + 1\cdot\mathcal{L}^{\text{web}}_{\text{CLIP}}$$
>
> | Thành phần | Chữa hạn chế nào |
> |---|---|
> | tương phản X-quang–báo cáo + 5,5 nghìn ROCOv2 | dạy đọc X-quang |
> | **chưng cất ×100 vào CLIP gốc đóng băng** | **chống quên ảnh thường** |
> | tương phản ảnh web–câu web | chống quên ảnh thường |
>
> *Chưng cất = giữ một bản CLIP gốc **đóng băng** làm mẫu; mỗi bước, trên cùng 32 cặp ảnh–câu web, bắt bản đang học giữ **vector của nó sát vector của mẫu** — cùng một ảnh thì ra gần cùng một vector. Mẫu không dạy cái đúng — mẫu giữ cho bản đang học **đừng trôi**.*
>
> **ViT-B/16 · 12 epoch *(không phải 30)* · 3 seed · không mượn thành phần nào của ConVIRT**

**Biểu đồ:** `fig33_pipeline_he_chon`

![fig33_pipeline_he_chon](figures/fig33_pipeline_he_chon.png) — pipeline một lượt huấn luyện, đọc từ trái sang: ba nguồn đầu vào (IU X-ray + ROCOv2 · cặp ảnh–câu web · **CLIP gốc đóng băng** ở hộp nét đứt xám) → hộp CLIP ViT-B/16 chạy **ba loss cùng lúc** → **một** bộ trọng số **dùng chung cho X-quang và ảnh thường** → chấm zero-shot bằng **bộ câu nhắc** `ensemble` 8 + 12. Mỗi mũi tên đánh số ①②③ đúng theo ba số hạng của công thức.

> **Lời nói (~39 giây):** "Cải tiến của nhóm không đổi kiến trúc CLIP một chữ nào — chỉ đổi những lực kéo mô hình trong lúc học. Theo sơ đồ: mũi tên một là ảnh X-quang và báo cáo IU, cộng năm nghìn rưỡi ảnh ROCOv2 cho đủ dữ liệu đúng miền, đây là phần dạy nó đọc X-quang. Mũi tên hai là chưng cất: giữ một bản CLIP gốc đóng băng làm mẫu, bắt bản đang học cho ra vector sát vector của mẫu trên cùng một ảnh, nhân trọng số một trăm — đây là cái neo chống quên. Mũi tên ba là trộn thêm cặp ảnh web và câu web ngay trong lúc học. Ba loss chạy đồng thời mỗi bước, ra một bộ trọng số duy nhất. Thêm hai chi tiết: mười hai epoch chứ không phải ba mươi, đúng bài học của ô đối chứng slide mười; và bộ câu nhắc dùng lúc chấm thì chọn trên tập kiểm định, không chạm test."

---

## Slide 13. CH3 · Kết quả — +44,0 điểm X-quang, chỉ hụt 0,5 điểm ảnh thường · Nguyệt · 0,60 phút

**Chữ trên slide:**

> # +44,0 điểm · giữ 99,4% · 1 mô hình
>
> | | CLIP B/16 gốc | Hệ được chọn | *ConVIRT* |
> |---|---|---|---|
> | Zero-shot RSNA | 40,3 | **84,3 ± 0,3** | *78,9* |
> | Zero-shot CheXpert | 42,8 | **79,8 ± 1,7** | *79,5* |
> | Văn bản→ảnh P@10 | 16,0 | **33,1 ± 3,0** | *20,8* |
> | **TB 4 tập ảnh thường** | **84,9** | **84,4 ± 0,2** | *không làm được* |
>
> *ConVIRT ở đây là ConVIRT chạy trên cùng IU X-ray, không phải số công bố.*

**Biểu đồ:** `fig31_danh_doi_clip`

![fig31_danh_doi_clip](figures/fig31_danh_doi_clip.png) — **ba cột ngang** (hệ được chọn, TB 3 seed ± độ lệch chuẩn) trên ba trong bốn hàng của bảng: zero-shot RSNA, zero-shot CheXpert, TB 4 tập ảnh thường. Mỗi cột có hai **vạch đứt làm mốc**: xám = CLIP B/16 gốc, xanh = ConVIRT cùng tập đánh giá — vạch xanh chỉ có ở hai hàng X-quang, vì ConVIRT không chấm được ảnh thường. Vạch chấm dọc ở 50 là mức đoán ngẫu nhiên. Cách đọc: **hai hàng trên, cột cam vượt xa cả hai vạch; hàng dưới, cột cam gần sát vạch xám.**

> **Lời nói (~36 giây):** "Đây là kết quả. Cột cam là hệ nhóm chọn, trung bình ba seed; vạch đứt xám là CLIP gốc, vạch xanh là ConVIRT chấm trên cùng tập. Hai hàng trên là X-quang: RSNA từ bốn mươi phẩy ba lên tám mươi tư phẩy ba, tăng bốn mươi bốn điểm, vượt cả vạch xanh; CheXpert từ bốn mươi hai phẩy tám lên bảy mươi chín phẩy tám — và xin để ý, cả hai vạch xám đều nằm dưới mức đoán ngẫu nhiên. Hàng dưới là phép kiểm tra quên: ảnh thường tám mươi tư phẩy bốn, gần sát vạch xám tám mươi tư phẩy chín, chỉ hụt không phẩy năm điểm. Hàng đó không có vạch xanh, vì ConVIRT không chấm được ảnh thường. Tất cả vẫn là một mô hình duy nhất."

---

## Slide 14. CH3 · Kiểm chứng — bỏ thử từng thành phần, cái nào cũng cần · Nguyệt · 0,50 phút

**Chữ trên slide:**

> ### Bỏ lần lượt từng thành phần khỏi hệ đã chọn
>
> | Bỏ gì | Thước đo | Trước → sau |
> |---|---|---|
> | bộ câu nhắc `ensemble` | ZS RSNA | 84,3 → **76,5** |
> | trộn cặp ảnh web | TB ảnh thường | 84,4 → 82,6 |
> | 5,5 nghìn ROCOv2 | văn bản→ảnh | 33,1 → 24,2 |
> | **chưng cất ×100** | TB ảnh thường | 82,5 → **55,0** |
>
> **Chưng cất không phải trang trí — bỏ nó là sụp 27 điểm ảnh thường**

**Biểu đồ:** `fig34_vi_sao_tung_thanh_phan`

![fig34_vi_sao_tung_thanh_phan](figures/fig34_vi_sao_tung_thanh_phan.png) — **tạ đơn**: mỗi hàng một thứ bị bỏ, **chấm cam = hệ được chọn, chấm xám = sau khi bỏ**, thanh xám nối hai chấm chính là phần mất đi. Khác bản cột cũ ở chỗ **đọc được cả giá trị thật**, không chỉ độ chênh. **Hình có 5 hàng, bảng trên slide có 4**: hàng trên cùng “toàn bộ phần tinh chỉnh” 84,3 → 40,3 là mốc *về lại CLIP gốc*, không phải một thành phần; dài nhất **trong các thành phần** là chưng cất 82,5 → 55,0. Ba thước đo khác thang nằm chung một trục nên **chỉ so trong dòng**; vạch chấm dọc ở 50 chỉ có nghĩa với hai dòng AUC.

> **Lời nói (~30 giây):** "Để chứng minh không thành phần nào là trang trí, nhóm bỏ thử từng cái. Chấm cam là trước, chấm xám là sau khi bỏ, thanh nối là phần mất đi. Bỏ bộ câu nhắc, zero-shot tụt gần tám điểm. Bỏ ROCOv2, tìm ảnh bằng câu tụt từ ba mươi ba xuống hai mươi tư. Thanh dài nhất trong các thành phần là chưng cất: ảnh thường sụp từ tám mươi hai phẩy năm xuống năm mươi lăm — đúng cái neo chống quên ở slide mười hai. Hàng dưới cùng là thanh ngắn nhất: bỏ phần trộn ảnh web thì ảnh thường chỉ hụt gần hai điểm, nhưng vẫn ngoài dao động giữa các seed. Hàng trên cùng chỉ là mốc: bỏ cả phần tinh chỉnh thì về đúng CLIP gốc, bốn mươi phẩy ba."

---

## Slide 15. Kết luận — ba câu trả lời, đóng góp và hạn chế · Nguyệt · 0,85 phút

**Bố cục — theo đúng slide kết luận của bản ConVIRT:** tiêu đề đánh số, một **dải nhãn nhỏ** ngay dưới tiêu đề, rồi **hai cột** — trái là *Đóng góp*, phải là *Hạn chế* ở trên và *Thảo luận* ở dưới — và **một mũi tên chốt** ở góc dưới trái. Mỗi gạch đầu dòng **một ý**, không quá hai dòng chữ.

**Chữ trên slide:**

> # 8. Kết luận, hạn chế và demo
>
> `Kết luận phần tái lập và phần cải tiến`
>
> ### Đóng góp  *(cột trái)*
>
> - **CH1 — Trọng số công bố cho đúng số bài báo:** 59/69 ô so sánh ngoài MNIST lệch **≤ 1 điểm**, trên cả 9 mô hình. Ô MNIST lệch thì dấu vết chỉ về **phía bài báo** (OpenCLIP đo độc lập cũng 79,2).
> - **CH2 — Thiếu 400 triệu cặp thì chỗ giản lược nào cũng làm tụt điểm.** Thiết kế **2×2** *(không có trong cả hai bài báo)* chỉ ra chỗ tụt nặng là **công thức**, không phải kiến trúc: đổi công thức **−10,3**, đổi kiến trúc chỉ **−1,5**.
> - **CH3 — Hệ ba loss được cả hai bên:** zero-shot X-quang **40,3 → 84,3** (ConVIRT 78,9), ảnh thường vẫn **84,4** so với 84,9. **Một** mô hình, không thêm lớp nào.
>
> ### Hạn chế  *(cột phải, trên)*
>
> - Không huấn luyện lại CLIP — mức 3 chỉ tái lập **thuật toán**, không tái lập quy mô.
> - Không có MIMIC-CXR; IU X-ray nhỏ hơn **~65 lần** → mọi so sánh với ConVIRT đều **trên cùng tập IU**.
> - Không chạy được probe ImageNet (cần 140 GB, ổ còn 44); 3 seed; ảnh web cho chưng cất lấy từ test Flickr30k/COCO.
>
> ### Thảo luận  *(cột phải, dưới)*
>
> - **3 trong 4 lỗi nhóm tìm được đều không ném ra lỗi** — tái lập chủ yếu là đi kiểm chính mình, không phải chạy thêm thí nghiệm.
> - Hướng tiếp: **MIMIC-CXR** để tách phần *thiếu dữ liệu* khỏi phần *thiếu phương pháp*.
>
> ➜ **Số của bài báo tái lập được; thứ không tái lập được là quy mô. Thêm neo chống quên thì một mô hình vừa đọc được X-quang vừa giữ được ảnh thường.**

**Biểu đồ:** **không có — slide kết luận để chữ**, đúng như slide kết luận của bản ConVIRT. Hình tổng `fig32_he_chon_so_clip_goc` (ba ô, đủ 10 thước đo) để ở **slide dự phòng D14**, mở khi bị hỏi số đầy đủ.

> **Lời nói (~51 giây):** "Kết luận, theo ba câu hỏi. Câu một: trọng số công bố cho đúng số bài báo ở năm mươi chín trên sáu mươi chín ô, trên cả chín mô hình; riêng ô MNIST thì dấu vết chỉ về phía bài báo chứ không phải phía nhóm. Câu hai: mất bốn trăm triệu cặp thì chỗ giản lược nào cũng làm tụt điểm, và thiết kế hai nhân hai — thí nghiệm không có trong cả hai bài báo — cho thấy tụt nặng là ở công thức: đổi công thức mất mười phẩy ba điểm, đổi kiến trúc chỉ mất một phẩy năm. Câu ba: hệ ba loss đưa zero-shot X-quang từ bốn mươi phẩy ba lên tám mươi tư phẩy ba, vượt ConVIRT, mà ảnh thường vẫn tám mươi tư phẩy bốn. Hạn chế lớn nhất: không huấn luyện lại CLIP, và không có MIMIC-CXR nên mọi so sánh với ConVIRT đều trên cùng tập IU. Và một điều nhóm muốn để lại: ba trong bốn lỗi tìm được đều không ném ra lỗi nào — tái lập chủ yếu là đi kiểm chính mình. Xin mời xem demo."

---

# DEMO — 5 phút cuối, gồm Q&A (Nguyệt chạy, cả ba trả lời)

**Chạy bằng `clip_repro/demo_clip.py`** — bốn tab, hai mô hình cạnh nhau. Kịch bản dưới đây **chỉ dùng những gì demo thật sự làm được**; tab 4 và ô nhãn tự gõ ở tab 3 để dành cho Q&A.

| Bước | Việc | Phút |
|---|---|---|
| 1 | Mở demo, **hai cột cạnh nhau**: `CLIP B/16 gốc` và `CLIP cải tiến`. Nói trước sẽ thấy gì, rồi mới bấm | 0:30 |
| 2 | **Tab 1 — Zero-shot X-quang.** Bấm một ca có **Tràn dịch màng phổi** trong danh sách sẵn | 1:20 |
| 3 | **Tab 2 — Tìm ảnh X-quang bằng câu.** Gõ một câu, so **top 5** của hai mô hình | 0:50 |
| 4 | **Tab 3 — Ảnh thường.** Bấm một ảnh **mèo**, rồi một ảnh **máy bay** trong STL-10 | 0:50 |
| 5 | Q&A | 1:30 |

**Bước 2 — đọc đúng ba thứ có trên màn hình:** điểm của từng bệnh trong 4 bệnh · **thứ hạng của phim trong 388 phim** (bao nhiêu phần trăm số phim thấp hơn) · **AUC của từng mô hình trên cả kho**, kèm nhãn MeSH thật của ca đó. Phải nói rõ: điểm zero-shot **không có ngưỡng sẵn**, nên đây **không phải phán quyết có bệnh / không bệnh** — bằng chứng nằm ở **hai cột AUC đặt cạnh nhau**. Và nói luôn: kho này là **tập kiểm định IU X-ray, chấm theo nhãn MeSH**, không phải RSNA — con số 40,3 → 84,3 của slide 13 là RSNA, đừng gọi màn hình này là "40,3 → 84,3 nhìn thấy được".

**Bước 3 — đây là thứ slide 13 ghi "văn bản→ảnh 16,0 → 33,1".** Gõ *"tràn dịch màng phổi hai bên"*, chọn nhãn để chấm; trang hiện top 5 của mỗi mô hình, đánh dấu **trúng / trượt** theo nhãn MeSH và cho biết **tỉ lệ nền** của nhãn đó trong kho để so với đoán mò. Câu tiếng Việt được dịch sang tiếng Anh trước và trang hiện bản dịch.

**Bước 4 — đây là phần "không quên"**, tức 84,4 so với 84,9 ở slide 15: zero-shot 10 lớp STL-10, hai mô hình đều đúng, kèm độ chính xác đã đo trên cả 8.000 ảnh test.

**Để dành cho Q&A, không diễn:** **tab 4** (gõ câu, tìm trong 8.000 ảnh STL-10 — trả lời "CLIP có sinh ảnh không": không, chỉ tìm ảnh có sẵn) và **ô nhãn tự gõ ở tab 3** (nhãn tự gõ dùng **một** mẫu câu `a photo of a {}.`, còn mặc định dùng **bộ ensemble** — đây mới là chỗ thấy được tác dụng của cách viết câu nhắc). **Tab 1 không có nút đổi bộ câu**, nó dùng bộ `ensemble` cố định trong mã, nên đừng hứa sẽ đổi bộ câu trên ảnh X-quang.

**Chuẩn bị trước, không làm tại chỗ:**

- **Chạy đúng trên máy đã có cache.** `clip_repro/runs/demo_cache/` hiện có đủ 4 tệp (388 phim + 8.000 ảnh STL-10, mỗi thứ × 2 mô hình). Máy khác hoặc xoá cache thì lần mở đầu phải mã hoá lại **~1 giờ CPU**.
- **Lệnh chạy:** `cd clip_repro` rồi `../convirt_repro/.venv/Scripts/python demo_clip.py`, mở `http://localhost:7861`. Mở và bấm thử **trước khi vào phòng**.
- **Không chắc có mạng thì thêm `--no-translate`** và gõ tiếng Anh ở tab 2, 3, 4: bản dịch tiếng Việt cần `sentencepiece` và tải `opus-mt-vi-en` lần đầu.
- **Chốt trước ca sẽ bấm.** Tab 1 có 4 bệnh (Tim to · Tràn dịch màng phổi · Xẹp phổi · Mờ phổi, viêm phổi), mỗi bệnh 2 ca sẵn cộng ca bình thường; các ca này do mã chọn theo thứ tự trong kho, **không chọn theo kết quả đẹp**, nên phải thử trước để biết ca nào nói rõ ý nhất.
- **Ảnh chụp màn hình dự phòng** của cả ba tab, đặt sẵn trong slide. Không bấm vào ảnh chưa thử bao giờ.

---

# Slide dự phòng (đặt sau slide 15, không trình bày)

**Cách dùng bảng này:** cột *Bỏ vào slide* là thứ phải chép sẵn vào PowerPoint, cột *Hình* là ảnh phải chèn. Nguồn số đều ở `BaoCao_IMRaD_CLIP.md`; mọi hình đều **đã vẽ sẵn** trong `figures/`, không phải vẽ thêm. Tám slide có hình: D4, D6, D8, D11, D14, D15, D16, D17; còn lại là bảng hoặc chữ. **18 slide dự phòng.**

| # | Bỏ vào slide | Hình | Mở khi bị hỏi |
|---|---|---|---|
| **D1** | Bảng **A.1** (8 tập zero-shot ViT-B/32, cột Nhóm · Bài báo · Chênh) và bảng **A.3** (6 tập linear probe, kèm C chọn được) | — *(`fig11` đã dùng ở slide 5)* | "số đầy đủ đâu" |
| **D2** | **Mục 2.7** — đủ 9 dòng thay đổi thiết lập, mỗi dòng kèm ràng buộc tài nguyên gây ra nó | — *(chữ)* | "sao không chạy probe ImageNet / sao chỉ 7 tập" — **quan trọng nhất**, vì đề cho phép đổi settings theo tài nguyên |
| **D3** | Phụ lục **B**, đúng phần `fig36` **không** vẽ: 8 biến thể trên **5 mô hình ResNet**, và ViT-B/32 — ba cách tiền xử lý cho **cùng một số 48,25**, fp16 cho 48,56 | — *(bảng; `fig36` đã ở slide 7)* | "chắc chắn không phải lỗi cài đặt?" |
| **D4** | Bảng **C.1** đủ 9 dòng, **có cột τ cuối** (τ học được 81,7 · λ = 0,5 82,1 · chiếu tuyến tính 82,7 · chỉ cắt vuông 82,8 nhưng ZS tụt còn 73,8) · thêm bảng **C.2** (2×2 đầy đủ) và **C.3** (loss kiểm định của bốn ô) | **`fig10_loss_muc3`** — cũng là ảnh thứ hai của slide 10 | "từng công tắc ra sao" · "sao ô nạp trọng số OpenAI lại tệ nhất" |
| **D5** | Bảng **A.6** — mốc ResNet-50 ImageNet, từng hiệu số nhóm / bài báo (6 dòng) | — | "không có probe ImageNet thì sao kiểm được luận điểm chính" |
| **D6** | Bảng **A.7** few-shot ViT-L/14@336px (6 dòng) + lý do hai tập không khớp là **hiệu ứng trần** | **`fig13_fewshot`** — linear probe 1–16 ảnh/lớp so với đường zero-shot | "few-shot lệch sao" |
| **D7** | Bảng **D.1** đủ 10 dòng + **D.2** cấu hình huấn luyện (`--distill 100 --mix-web 1 --web-coco`) | — | "cấu hình hệ được chọn là gì" |
| **D8** | Công thức trộn trọng số θ(α) = (1 − α)·θ_gốc + α·θ_tinh chỉnh, và vì sao nhóm **không** chọn cách này | **`fig17_wiseft`** — α = 0 / 0,25 / 0,5 / 0,75 / 1 | "có cách khác giữ ảnh thường không" |
| **D9** | **Mục 2.8** — 3 seed, trung bình ± độ lệch chuẩn, mức đoán ngẫu nhiên của từng thước đo (50 cho AUC, 12,5 cho P@10) | — | "có chắc không phải nhiễu" |
| **D10** | **Mục 4.3** — điều nhóm nghĩ sai lúc đầu (tưởng phải *thêm* thành phần ConVIRT; hoá ra khi đã có ROCOv2, bỏ chúng đi còn tốt hơn: văn bản→ảnh 29,1 → 33,1) | — | "quá trình làm thế nào" — đáng trả lời, nó cho thấy nhóm tự sửa giả thuyết |
| **D11** | Tham số loss: τ **học được**, N = 32.768 so với N = 32 của ConVIRT, λ = 0,5 so với 0,75 | **`fig23_tuong_phan_clip`** — ma trận N×N 4×4 và loss đối xứng | "loss tương phản cụ thể tính thế nào" |
| **D12** | **Vì sao CLIP vẫn là đóng góp lớn** — nội dung đầy đủ ở ngay dưới bảng này | — *(chữ)* | "CLIP chỉ hơn ConVIRT ở dữ liệu thì bài báo có ý nghĩa gì" · "sao không dùng thẳng ConVIRT" |
| **D13** | **Chưng cất là gì, vì sao ×100** — nội dung đầy đủ ở ngay dưới bảng này | — *(chữ)* | "chưng cất nghĩa là sao" · "sao chọn một trăm" · "có cách chống quên nào khác không" |
| **D14** | Một dòng dẫn: đủ 10 thước đo của hệ cải tiến — X-quang AUC (3), X-quang P@10 (2), ảnh thường (4 tập + TB) | **`fig32_he_chon_so_clip_goc`** — cột cam = hệ được chọn, vạch đứt xám = CLIP gốc, vạch đứt xanh = ConVIRT | "cho xem toàn bộ số của hệ cải tiến" · "ngoài RSNA ra thì sao" |
| **D15** | **Chín mô hình của mức 1 là gì:** 4 ViT (B/32 · B/16 · L/14 · L/14@336px) + 5 ResNet. Nói thẳng phạm vi: **5 ResNet chỉ chạy 6 tập**, linear probe đầy đủ chỉ có ở B/32, và MNIST thấp hơn bài báo ở **cả 9/9 mô hình** ở cấu hình mặc định. Chênh **chỉ tăng theo cỡ trong nhóm ViT**; với ResNet thì ngược — RN50x64 to nhất mà lệch nhỏ nhất (−5,0), RN50x4 lệch lớn nhất (−26,2) | **`fig12_co_mo_hinh`** — chuỗi **4 ViT**, mỗi tập một ô, nét cam = nhóm, vòng đen = bài báo. *Hình này không vẽ 5 ResNet, đừng nói nó là "9 mô hình"* | "chín mô hình là những mô hình nào" · "cỡ mô hình ảnh hưởng ra sao" |
| **D16** | Bảng **A.2** — chặng tăng nhờ cách viết câu nhắc trên **mọi** tập, không riêng ImageNet (slide 5 chỉ đưa 58,97 → 62,04 → 63,32 của ImageNet; ImageNetV2 là 51,79 → 54,76 → 55,96) | **`fig6_imagenet_prompt`** — ba kiểu prompt so với mốc 63,2 | "cách viết câu nhắc ảnh hưởng mọi tập hay chỉ ImageNet" |
| **D17** | **CLIP không xử lý được phủ định:** câu "không có X" nằm gần câu "có X" hơn là gần câu bình thường — hạn chế của zero-shot trong y tế mà nhóm tự phát hiện | **`fig9_phu_dinh`** — *(vẽ cho bản ConVIRT, dùng lại được)* | "zero-shot X-quang có thật sự hiểu không" · "có dám dùng lâm sàng không" |
| **D18** | **Mười bảy mô hình mức 3 là những mô hình nào** — nội dung đầy đủ ở ngay dưới bảng này. Nói thẳng: chỉ **10 trong 17** là về chuyện giản lược, 6 cái còn lại là seed và siêu tham số | — *(bảng)* | "mười bảy mô hình là những cái nào" · "huấn luyện hết bao lâu" |

---

## Nội dung slide D12 — Vì sao CLIP vẫn là đóng góp lớn

Slide này **không trình bày**, chỉ mở khi bị hỏi. Nó trả lời đúng một câu: nếu CLIP chỉ
hơn ConVIRT ở dữ liệu, thì bài báo đóng góp gì?

**Chữ trên slide:**

> ### CLIP không phát minh kiến trúc — nó chứng minh một mệnh đề
>
> | | ConVIRT | CLIP |
> |---|---|---|
> | Hỏi gì | văn bản có giúp biểu diễn ảnh y khoa tốt hơn không? | văn bản ở quy mô web có **thay được nhãn** không? |
> | Bước cuối | vẫn cần nhãn (linear probe) | **không cần nhãn** — zero-shot bằng câu, mở vốn từ |
>
> ### Bốn giản lược không phải lười — chúng là **điều kiện để scale**
>
> - bỏ khởi tạo sẵn là **bắt buộc**: nếu khởi tạo từ ResNet đã học ImageNet thì mệnh đề "zero-shot ImageNet sánh ResNet-50 có giám sát" **tự sụp**
> - chiếu tuyến tính · loss đối xứng · chỉ cắt vuông → rẻ mỗi bước → batch **32.768** (ConVIRT: **32**)
>
> ### Và nhóm đo ra **điều kiện** của mệnh đề — thứ bài báo không làm
>
> - mất 400 triệu cặp: từng giản lược đều làm tụt điểm, bỏ hết cùng lúc → mức ngẫu nhiên
> - tụt nặng ở **công thức**, không ở kiến trúc: 2×2 cho **−10,3** so với **−1,5** điểm
> - ở miền chuyên, CLIP gốc **40,3** — dưới mức đoán ngẫu nhiên 50
> - **MNIST 88,3 không dùng lại được** bằng trọng số công khai (nhóm đo 79,2)

**Biểu đồ:** không có. Đây là slide chữ, mở ra để trả lời, không để trình bày.

> **Lời nói (~50 giây, chỉ khi bị hỏi):** "Câu hỏi hay, và nhóm có chuẩn bị. CLIP đúng là không
> phát minh kiến trúc mới — slide mười của nhóm cho thấy đổi kiến trúc chỉ mất một phẩy năm điểm.
> Nhưng ConVIRT hỏi một câu khác: văn bản có giúp biểu diễn tốt hơn không, và bước cuối vẫn cần
> nhãn. CLIP hỏi: văn bản ở quy mô web có thay hẳn được nhãn không, cho bất kỳ bài nào. Trước
> CLIP không ai biết câu đó đúng hay sai. Thứ hai, bốn chỗ giản lược không phải làm biếng mà là
> điều kiện để chạy được bốn trăm triệu cặp: ba chỗ cắt chi phí mỗi bước nên batch lên ba mươi
> hai nghìn, còn chỗ thứ tư — bỏ trọng số khởi tạo sẵn — thì bắt buộc, vì nếu khởi tạo từ một
> ResNet đã học nhãn ImageNet thì mệnh đề zero-shot ImageNet không còn nghĩa gì. Và điểm cuối:
> nhóm không bảo CLIP hoàn hảo. Nhóm đo ra mệnh đề ấy đúng trong điều kiện nào — mất quy mô thì
> hỏng, ở miền chuyên thì dưới mức đoán bừa, và có một ô số không dùng lại được. Đó mới là phần
> bài báo không làm."

**Lưu ý khi trả lời:** lập luận "khởi tạo từ ResNet-ImageNet thì mệnh đề tự sụp" là **suy luận
của nhóm**, không phải câu trích từ bài báo. Nói rõ như vậy nếu bị hỏi nguồn. Ba ý còn lại đều
có số của nhóm làm chỗ dựa: độ bền ở slide 6, 2×2 ở slide 10, MNIST ở slide 7.

---

## Nội dung slide D13 — Chưng cất là gì, và vì sao ×100

Mở khi bị hỏi về loss thứ hai của hệ cải tiến.

**Chữ trên slide:**

> ### Chưng cất = neo bản đang học vào một bản mẫu đóng băng, không phải học từ nhãn
>
> 1. Giữ **hai bản CLIP**: bản OpenAI **đóng băng** (**mẫu**, tiếng Anh gọi là *teacher*) và bản đang tinh chỉnh (**bản đang học**, *student*)
> 2. Cho **cả hai** mã hoá cùng 32 ảnh web và 32 câu đi kèm → mỗi bên một bộ vector
> 3. Phạt theo **cosine**: vector của bản đang học lệch khỏi vector của mẫu bao nhiêu thì phạt bấy nhiêu *(dạng LwF, phạt trên đặc trưng — không phải KL trên ma trận)*
>
> $$\mathcal{L}_{\text{distill}} = \Big(1 - \overline{\cos}\big(\mathbf{v}^{\text{học}}, \mathbf{v}^{\text{gốc}}\big)\Big) + \Big(1 - \overline{\cos}\big(\mathbf{u}^{\text{học}}, \mathbf{u}^{\text{gốc}}\big)\Big)$$
>
> | ViT-B/16, 3 seed · CLIP gốc 84,9 | TB 4 tập ảnh thường |
> |---|---|
> | có chưng cất ×100 (`kd100`) | **81,7** — giữ **96%** |
> | **bỏ chưng cất** (tinh chỉnh thường) | **24,0** — còn **28%** |
>
> **Vì sao đúng ×100:** quy tắc đặt trước — lấy mức phạt **mạnh nhất** mà loss kiểm định IU
> không kém bản tinh chỉnh thường quá 1%. `kd100` kém 0,7% → đạt; nặng hơn nữa thì neo bắt đầu
> cản việc học X-quang.
>
> **Hai cách chống quên khác đều trượt cùng quy tắc:** L2-SP (phạt trọng số lệch khỏi gốc) nhẹ
> nhất đã kém 2,1%; chỉ học 4 khối cuối kém 2,2%. WiSE-FT sửa quên **sau** khi học, còn chưng cất
> giữ mô hình **trong lúc** học — và chưng cất thắng: ảnh thường **81,7** so với **72,8**.

**Biểu đồ:** không có, hoặc dùng lại `fig34_vi_sao_tung_thanh_phan` — dòng "Chưng cất ×100" có thanh xám dài thứ hai (−27,5 điểm), chỉ sau dòng bỏ toàn bộ phần tinh chỉnh.

> **Lời nói (~40 giây, chỉ khi bị hỏi):** "Chưng cất tri thức là bắt mô hình đang học bắt chước một
> mô hình mẫu thay vì học từ nhãn. Ở đây nhóm giữ hai bản CLIP: bản gốc của OpenAI đóng băng làm
> mẫu, và bản đang tinh chỉnh là bản đang học. Mỗi bước, nhóm lấy một batch ảnh và câu lấy từ web,
> cho cả hai cùng mã hoá, ra hai bộ vector, rồi phạt theo cosine: cùng một ảnh mà bản đang học cho ra
> vector lệch khỏi vector của mẫu bao nhiêu thì phạt bấy nhiêu. Bản mẫu không dạy cái gì đúng cả — nó
> chỉ giữ cho bản đang học đừng trôi khỏi chính nó lúc ban đầu. Con số: bỏ chưng
> cất thì ảnh thường sụp từ tám mươi tư phẩy chín xuống hai mươi tư, giữ thì được tám mươi mốt
> phẩy bảy, tức chín mươi sáu phần trăm. Hệ số một trăm không phải chọn bừa: quy tắc đặt trước là lấy mức phạt mạnh nhất mà loss
> kiểm định không kém bản tinh chỉnh thường quá một phần trăm, và một trăm kém không phẩy bảy."

---

## Nội dung slide D18 — Mười bảy mô hình mức 3

Mở khi bị hỏi “17 mô hình là những cái nào”. Mỗi dòng là **một lần tiền huấn luyện riêng** trên cùng 3.426 cặp IU X-ray,
cùng batch 32, cùng 30 epoch, cùng cách chấm — khác nhau đúng phần ghi ở cột *Khác gì*.
Cột cuối là **RSNA linear probe 1% nhãn (AUC)**, trung bình ± độ lệch chuẩn qua 5 seed probe; **50 là đoán ngẫu nhiên**.

**Chữ trên slide:**

> ### 17 mô hình, nhưng chỉ 10 cái trả lời câu hỏi về giản lược
>
> | # | Tên trong mã | Khác gì so với ConVIRT mặc định | RSNA 1% |
> |---|---|---|---|
> | 1 | `convirt_iu` | — *(mốc)* | 82,4 ± 0,1 |
> | 2 | `seed1` | seed 1 | 82,3 ± 0,2 |
> | 3 | `seed2` | seed 2 | 81,7 ± 0,1 |
> | 4 | `tau0.01` | τ cố định 0,01 | 83,0 ± 0,3 |
> | 5 | `tau1` | τ cố định 1 | 80,6 ± 0,4 |
> | 6 | `bs16` | batch 16 | 81,5 ± 0,4 |
> | 7 | `bs128` | batch 128 | 83,3 ± 0,2 |
> | **8** | `linear_proj` | **① chiếu tuyến tính** | 82,7 ± 0,7 |
> | **9** | `learn_tau` | **② τ học được** | 81,7 ± 0,3 |
> | **10** | `lam0.5` | **③ λ = 0,5** | 82,1 ± 0,3 |
> | **11** | `clip_aug` | **④ chỉ cắt vuông + cả báo cáo** | 82,8 ± 0,3 |
> | **12** | `clip_style` | gộp ①②③④, **giữ** khởi tạo sẵn | 71,2 ± **16,2** |
> | **13** | `clip_scratch` | gộp ①②③④ + **từ đầu** | 61,1 ± 5,5 |
> | **14** | `convirt_scratch` | công thức ConVIRT, kiến trúc ConVIRT, từ đầu | 61,7 ± 7,2 |
> | **15** | `clip_arch_convirt` | công thức ConVIRT, **kiến trúc CLIP**, từ đầu | 60,2 ± **13,2** |
> | **16** | `clip_arch` | công thức CLIP, kiến trúc CLIP, từ đầu | 49,9 ± 3,9 |
> | **17** | `clip_arch_init` | như 16, **nạp trọng số OpenAI** | 46,7 ± **15,5** |
>
> **1–7 là nền: dao động seed và siêu tham số — chưa đổi gì kiểu CLIP**
> **8–11 là bốn công tắc · 12–13 là gộp · 14–17 là thiết kế 2×2 và ô đối chứng**

**Biểu đồ:** không có — đây là slide bảng, mở ra để trả lời. Số đọc thẳng từ `convirt_repro/results/iu_exp_rsna1.jsonl`.

**Lưu ý khi trả lời:**

- **Dòng 1–7 không phải phần CH2.** Chúng thuộc phần tái lập Table 3–4 của ConVIRT, nhóm giữ lại vì chúng cho biết **bao nhiêu điểm là nhiễu**: đổi seed đã làm điểm đổi 0,7 điểm, đổi batch làm đổi 1,8 điểm. Bất kỳ chênh lệch nào nhỏ hơn chừng ấy thì đừng kết luận gì.
- **Dòng 12–17 có độ lệch chuẩn rất lớn** (13,2 · 15,5 · 16,2). Đây là dấu hiệu mô hình đã sụp chứ không phải probe kém — xem Phụ lục C.3: loss kiểm định của chúng đứng nguyên ở 3,438, đúng mức $\log 32$.
- **± ở đây là 5 seed của riêng bước probe**, không phải 5 lần huấn luyện. Mỗi dòng chỉ có **một** checkpoint.
- Huấn luyện chia đôi máy: dòng 2–8 chạy máy Toại, dòng 9–13 chạy máy Nha, đánh giá dồn về một máy.

---

# Việc còn phải làm

1. ~~Vẽ 2 hình mới~~ — **xong 7/12:** `fig36_mnist_bien_the` (slide 7), `fig37_matran_2x2` (slide 10), `fig38_vi_sao_cai_tien` (slide 11) và `fig39_pipeline_clip` (slide 8), đều nằm trong `figures/`.
2. **Cắt file này thành ba file** theo kế hoạch: `report/slide_phan1.md` (Nha, slide 1–6), `slide_phan2.md` (Toại, 7–10), `slide_phan3.md` (Nguyệt, 11–15 + demo).
3. Ghi **"nhóm"** hoặc **"bài báo"** ở tiêu đề mỗi bảng và mỗi biểu đồ, để người nghe không lẫn hai nguồn số.
4. Nguồn hình của bài báo ghi ở chân hình: "[Radford et al., 2021, arXiv:2103.00020]".
5. Mỗi người **bấm đồng hồ** một lượt phần mình. Quá giờ thì **cắt chữ trên slide, không nói nhanh hơn** — chữ trên slide đã là mức tối thiểu để hiểu, phần còn lại nằm ở lời nói.
6. Chạy liền ba phần một lượt trước buổi thi: hai chỗ nối (slide 6→7 và 10→11) là chỗ dễ trùng ý nhất.
7. Mỗi người phải trả lời được về **mọi** slide trong phần mình, kể cả dự phòng — đề cho 5 phút Q&A và không chia câu hỏi theo người.
