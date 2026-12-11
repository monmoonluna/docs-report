# Hai cách bổ sung "ý tưởng CLIP" — bản nháp để chọn

Vấn đề cần lấp: cả 15 slide không chỗ nào nói CLIP **học bằng cách gì**, và chữ **zero-shot** xuất hiện ở slide 5 mà chưa từng được định nghĩa.

Cả hai option dùng **cùng một nội dung lõi** (ba dòng dưới đây), chỉ khác chỗ đặt và cách tính giờ.

---

# OPTION 1 — Thêm khối vào đầu slide 3

Giữ nguyên 15 slide, không đổi số, không đổi mục lục.

## Slide 3. Ý tưởng CLIP và ba rào cản tái lập · Nha · 1,00 phút

*(tiêu đề cũ: "Bối cảnh — ba rào cản, nên nhóm chia thành ba mức")*

**Chữ trên slide:**

> ### CLIP học bằng cách ghép ảnh với câu mô tả của chính nó
>
> - Đúng cặp thì **kéo lại**, sai cặp thì **đẩy ra** — trên **400 triệu cặp ảnh–văn bản web**
> - **→ Phân loại không cần nhãn:** viết một câu cho mỗi lớp, xem câu nào gần ảnh nhất. Đây là **zero-shot**
> - **Luận điểm của bài báo:** đủ quy mô thì zero-shot **ngang mô hình huấn luyện có nhãn**
>
> ### Nhưng đúng ba thứ làm nên luận điểm đó đều không có
>
> - **WIT 400 triệu cặp** — không công bố
> - **`openai/CLIP`** — chỉ có mã suy luận, không có mã huấn luyện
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

**Biểu đồ:** hai hình. Hình chính vẫn là `fig1_quy_trinh_tai_lap_clip` (ba làn Mức 1 · Mức 3 · Cải tiến). Thêm **`fig23_tuong_phan_clip` cỡ nhỏ ở góc trên** — chỉ cần phần **ma trận N×N với đường chéo là cặp đúng**, bỏ phần công thức; công thức đầy đủ vẫn ở slide dự phòng D11.

> **Lời nói (~62 giây):** "Xin nói ý tưởng của CLIP trong một câu: nó học bằng cách ghép ảnh với câu mô tả của chính ảnh đó — đúng cặp thì kéo lại gần, sai cặp thì đẩy ra xa, làm vậy trên bốn trăm triệu cặp ảnh và văn bản lấy từ web. Được như thế thì phân loại không cần nhãn nữa: chỉ cần viết một câu cho mỗi lớp rồi xem câu nào gần ảnh nhất. Đó là zero-shot, và luận điểm của bài báo là khi quy mô đủ lớn thì zero-shot ngang mô hình huấn luyện có nhãn. Vấn đề là đúng ba thứ làm nên luận điểm đó đều không có: tập bốn trăm triệu cặp không được công bố, kho mã của OpenAI chỉ có phần suy luận, và chi phí gốc là năm trăm chín mươi hai GPU mười tám ngày trong khi nhóm có một CPU và một GPU cá nhân. Nên nhóm đổi câu hỏi: phần nào kiểm được bằng tài nguyên thật. Mức một kiểm kết quả đã công bố, đủ chín trên chín mô hình. Mức ba kiểm thuật toán, mười bảy mô hình. Mức hai cố ý không làm, và đây là quyết định phương pháp chứ không phải thiếu máy: chính bài báo cho thấy ResNet-50 trên mười lăm triệu ảnh chỉ được ba mươi mốt phần trăm, mà một con số thấp như vậy không phân biệt được phương pháp sai với dữ liệu chưa đủ."

**Hai câu đã cắt khỏi lời nói cũ** để lấy chỗ: *"Xin nói ngay điều kiện: bài báo này không tái lập được theo cách thông thường."* và *"Đây là tiền đề của đề tài chứ không phải lý do dừng."* — ý của chúng nay đã nằm trong câu "đúng ba thứ làm nên luận điểm đó đều không có", nói một lần là đủ.

## Tính lại giờ cho Option 1

| Slide | Cũ | Mới | Cắt gì |
|---|---|---|---|
| 3 | 0,80 | **1,00** | thêm ý tưởng CLIP, cắt 2 câu dư |
| 4 | 0,70 | **0,60** | gộp hai lớp kiểm chứng ②③ thành một câu ("hai lỗi thư viện, cả hai đều không ném lỗi") |
| 6 | 0,60 | **0,50** | bỏ câu dẫn lại ImageNetV2, vào thẳng ba luận điểm |

Nha vẫn **3,40** · Toại 3,25 · Nguyệt 3,35 · tổng **10,00 phút**. Mục lục, số slide, tên phần: **không đổi gì**.

---

# OPTION 2 — Một slide riêng, đặt ngay sau mục lục

Thành **16 slide**, mọi slide từ 3 trở đi **dịch số lên 1** (slide 3 cũ → slide 4, …, slide 15 cũ → slide 16).

## Slide 3. CLIP làm gì — và vì sao "zero-shot" là chữ quan trọng nhất · Nha · 0,45 phút

**Bố cục:** một slide **ba khối ngang**, đọc từ trái sang: *Học thế nào* → *Dùng thế nào* → *Luận điểm*. Chữ to, ít dòng — đây là slide để người nghe nhìn một lần là hiểu, không phải slide để đọc.

**Chữ trên slide:**

> # 01. Ý tưởng CLIP
>
> ### ① Học thế nào
>
> Ghép ảnh với **câu mô tả của chính nó**. Đúng cặp thì **kéo lại**, sai cặp thì **đẩy ra**.
> Không có nhãn lớp nào cả — chỉ có ảnh và câu, **400 triệu cặp** lấy từ web.
>
> ### ② Dùng thế nào
>
> Viết **một câu cho mỗi lớp** → xem câu nào **gần ảnh nhất** → đó là lớp dự đoán.
> Mô hình chưa từng thấy nhãn của tập đó. Đây là **zero-shot**.
>
> ### ③ Luận điểm của bài báo
>
> Đủ quy mô thì zero-shot **ngang mô hình huấn luyện có nhãn** — ImageNet **76,2%**, đúng bằng **ResNet-101 có giám sát**.
>
> *Khác ConVIRT ở đâu: cùng một cách học, khác **quy mô** (400 triệu cặp web, so với dữ liệu X-quang của một bệnh viện) và khác **bốn chỗ giản lược** — slide 09.*

**Biểu đồ:** `fig23_tuong_phan_clip` — **ma trận N×N, đường chéo là cặp đúng**. Dùng cả hình, kể cả phần công thức loss đối xứng (nhưng **không đọc công thức**, chỉ chỉ vào đường chéo). Khi dùng option này thì **slide dự phòng D11 chỉ còn phần tham số** (τ học được, N = 32.768 so với 32, λ = 0,5 so với 0,75).

> **Lời nói (~27 giây):** "Trước khi vào phần tái lập, xin nói ý tưởng CLIP trong ba câu. Thứ nhất, nó học bằng cách ghép ảnh với câu mô tả của chính ảnh đó: đúng cặp kéo lại, sai cặp đẩy ra, trên bốn trăm triệu cặp lấy từ web, không có nhãn lớp nào. Thứ hai, khi dùng thì chỉ cần viết một câu cho mỗi lớp rồi xem câu nào gần ảnh nhất — mô hình chưa từng thấy nhãn của tập đó, nên gọi là zero-shot. Thứ ba, luận điểm của bài báo: khi quy mô đủ lớn, zero-shot ngang mô hình huấn luyện có nhãn — bảy mươi sáu phẩy hai phần trăm trên ImageNet, đúng bằng ResNet-101 có giám sát. So với ConVIRT buổi trước thì cùng một cách học, chỉ khác quy mô và khác bốn chỗ giản lược."

## Slide 4 (slide 3 cũ) — giữ nguyên chữ, chỉ sửa một dòng mở

Dòng tiêu đề trong slide đổi từ *"Bài báo này không tái lập được theo cách thông thường"* thành **"Nhưng đúng ba thứ làm nên luận điểm đó đều không có"**, để nối liền với slide trước. Lời nói cắt câu mở *"Xin nói ngay điều kiện…"*, vào thẳng ba rào cản.

## Mục lục phải sửa — đây là cái giá của Option 2

Mục lục hiện 8 mục, **hai cột 4 + 4** đúng mẫu ConVIRT. Thêm slide này thì có hai cách, cả hai đều phải chấp nhận một nhược điểm:

- **Cách A — vẫn 8 mục, không thêm dòng.** Mục **01** đổi chữ thành *"Ý tưởng CLIP và ba rào cản tái lập"* và nay trỏ tới **hai** slide (3 và 4). Giữ được bố cục 4 + 4 y hệt ConVIRT. **Đây là cách tôi chọn.**
- **Cách B — thành 9 mục.** Thêm dòng **01** *"Ý tưởng CLIP và zero-shot"*, các mục cũ dồn xuống 02–09. Mạch rõ hơn nhưng **mất bố cục 4 + 4** — thành 5 + 4, không còn giống mẫu ConVIRT nữa.

## Tính lại giờ cho Option 2

| Slide | Cũ | Mới | Cắt gì |
|---|---|---|---|
| **3 (mới)** | — | **0,45** | — |
| 4 *(3 cũ)* | 0,80 | **0,65** | cắt câu mở, vào thẳng ba rào cản |
| 5 *(4 cũ)* | 0,70 | **0,60** | gộp hai lớp kiểm chứng ②③ thành một câu |
| 6 *(5 cũ)* | 0,75 | **0,65** | bỏ nhắc lại chặng prompt (nay đã có "zero-shot" ở slide 3) |
| 7 *(6 cũ)* | 0,60 | **0,50** | bỏ câu dẫn lại ImageNetV2 |

Nha vẫn **3,40** · Toại 3,25 · Nguyệt 3,35 · tổng **10,00 phút**.

---

# So hai option

| | Option 1 — thêm vào slide 3 | Option 2 — slide riêng |
|---|---|---|
| Số slide | **15, không đổi** | **16**, mọi slide từ 3 dịch số lên 1 |
| Mục lục | không đổi | phải sửa chữ mục 01 (hoặc thành 9 mục) |
| Thời gian cho ý tưởng CLIP | ~20 giây, lẫn trong slide bối cảnh | **~27 giây, slide riêng, người nghe chắc chắn nhận ra** |
| Slide 3 nặng hay nhẹ | **nặng** — 3 khối chữ + bảng 3 dòng + 2 hình trên một slide | nhẹ, mỗi slide một việc |
| Phải cắt bao nhiêu chỗ khác | 2 slide (4, 6) | 4 slide (4, 5, 6, 7) |
| Rủi ro với yêu cầu "không kể lại bài báo" | thấp — nó là một phần của slide bối cảnh | hơi cao hơn — **một slide riêng nói về bài báo**, cần nói nhanh và nối ngay sang "ba thứ đó đều không có" |
| Công sửa file | nhỏ, một chỗ | lớn, đổi số 13 slide + mục lục + mọi dòng tham chiếu chéo |

**Nếu phải chọn giúp:** **Option 1**. Lý do chính không phải công sửa, mà là **ba rào cản chỉ có nghĩa ngay sau khi biết CLIP là gì** — đặt chúng cạnh nhau trên một slide thì mạch "đây là luận điểm → đúng ba thứ làm nên nó đều không có → nên tách ba mức" đi liền một hơi, không bị ngắt bởi một lần chuyển slide. Nhược điểm slide nặng chữ thì xử lý được bằng cách để khối ① cỡ chữ to và hai khối sau nhỏ hơn.

**Chọn Option 2 nếu:** thầy đã nhận xét thẳng là thiếu cái nhìn tổng thể và muốn thấy **một slide hẳn hoi** cho nó — khi đó một slide riêng là câu trả lời rõ ràng hơn, và đáng đổi lấy công đổi số.
