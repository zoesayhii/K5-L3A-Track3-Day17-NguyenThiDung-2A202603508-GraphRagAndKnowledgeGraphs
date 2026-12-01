# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Thị Dung · **MSSV:** 2A202603508 · **Provider / model:** `LLM_PROVIDER=openai` (endpoint tương thích OpenAI của Gemini), `MODEL_STRONG=gemini-3.8-flash`, `MODEL_FAST=gemini-3.1-flash-lite`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống gọi cùng `llm.chat` (cùng client, model, `max_tokens`) và cùng `ANSWER_SYSTEM` + `generate()`; chỉ ngữ cảnh khác nhau. Token đếm theo từng thread (`threading.local`); `imap`/`pmap` gộp bộ đếm của worker vào bộ đếm của thread gọi (`_merge`, có khoá). Benchmark `reset_usage()` cho mỗi câu nên mỗi dòng chỉ tính chi phí của chính nó, không tính judge.
2. **Metadata:** `url, title, section, prev, next, links, symbols`. `next` → cạnh `NEXT`; `links` → `LINKS_TO` và tool `follow_links` (Part 3); `symbols` → `MENTIONS`/`MEMBER_OF` (Part 5) và seed kiểu Symbol (Part 6).
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán flat thua ở loại nào: flat (BM25+vector, RRF, top-k chunk một lần) sẽ thua nhiều nhất ở **multi_hop** và **cross_component**, vì câu trả lời nằm rải ở nhiều trang nối với nhau qua `links`/`symbols` mà một lần truy hồi theo độ giống từ khoá/ngữ nghĩa khó gom đủ; kế đến là **aggregation** (cần tổng hợp nhiều chunk, top-k dễ thiếu) và **conflict** (hai nguồn mâu thuẫn, flat không biết chọn bản đúng). Flat sẽ ổn ở **single_hop**, và ở **unanswerable** thì phụ thuộc vào việc LLM có từ chối hay bịa khi ngữ cảnh gần giống nhưng không đủ.

## 1. Khám phá corpus

| Section | Trang | Section | Trang |
|---|---|---|---|
| timeline-js | 24 | integrations | 6 |
| timeline-react | 21 | about | 5 |
| examples | 13 | graph-nexus | 3 |
| features | 12 | site | 1 |
| installing | 10 | basics / best-practices | 8 / 7 |

Dài nhất: `timeline-js-api` (41.246 ký tự), `timeline-react-api` (34.757); ngắn nhất: `examples-teammessages` (105). **17 cặp gần trùng** (Jaccard shingle-5 ≥ 0.5), gần như toàn cặp js/react (`handling-time` 0.98, `time-zones` 0.97, `entities` 0.85). Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8).

Nhận xét: 45/110 trang thuộc hai bộ Timeline gần như bản sao nhau, nên top-k dễ bị chiếm bởi bản trùng; câu hỏi như q06, q09, q17 cần ghép ≥ 2 trang; và q11 cho thấy chính tài liệu tự mâu thuẫn (xem mục 4), điều mà truy xuất theo chunk không tự phát hiện được.

## 2. Chunking, BM25, flat RAG

Gold-page recall@6 (BM25, 23 câu có gold): `fixed` 30/34 = 0.88, `heading` 31/34 = 0.91; đủ gold: 19/23 so với 20/23. Chỉ **1/23 câu khác nhau**:

| Câu | Gold | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|
| q11 | pdf-export, about-security, third-party-libraries | 2/3 | **3/3** |
| q09 | map-mode, combos | 1/2 | 1/2 |
| q10 | 3d-view, map-mode | 1/2 | 1/2 |
| q18 | deprecation-process, installing-upgrading | 1/2 | 1/2 |
| q01 | webgl | 1/1 | 1/1 |

Vì sao breadcrumb giúp BM25: chunk mang tên trang và đường dẫn heading nên từ khoá của chủ đề xuất hiện trong chunk dù thân đoạn không nhắc lại (vd. `PDF Export > Dependencies`). Tokenizer tách `camelCase`/dotted (`setMapMode` → `set map mode`) nên truy vấn bằng từ thường vẫn khớp tên API. Bằng chứng ở đây yếu (chênh 1 gold page, cỡ mẫu nhỏ).

## 3. Agentic loop

Chạy lại 25 câu, đọc trace từ cache: **21/25 dừng ngay ở bước 1** (đánh giá đủ ngữ cảnh), 2 câu (q07, q13) cần thêm 1 lần `search`, 2 câu `unanswerable` (q24, q25) không bao giờ đủ ngữ cảnh.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 | 1 | `answer` | đủ ngữ cảnh |
| q07 | 2 | `search(Betweenness Closeness EigenC…)` → `answer` | đủ ngữ cảnh sau 1 truy vấn bổ sung |
| q24 | 4 | `search` ×4 (license, pricing…) | hết ngân sách bước, `sufficient=False` |
| q25 | 2 | `search` ×2 (Svelte) | kẹt (không có gì mới), `sufficient=False` |

**Không câu nào dùng `follow_links`** hoặc `open_page`, nên tôi không có ví dụ cho dòng "phải follow_links" của mẫu. Chi phí: agentic 2.2 lời gọi/câu và 2030 token vào, so với flat 1.0 và 1057, tức khoảng gấp đôi lời gọi và token (cost/q 0.0013 so với 0.0011 USD), đổi lại accuracy 94% so với 88%.

## 4. Compiled wiki

- Có mâu thuẫn PDF, trích từ `data/wiki/_lint.md` (mục `export`): *"CONFLICT: PDF export has no external dependencies because the PDF writer is built into Nexus [graph-nexus-features-pdf-export] vs Nexus PDF export requires the PDFKit library [graph-nexus-integrations-third-party-libraries]."* **Kiểm tra trang gốc:** `pdf-export.md` dòng 18–20 ("## Dependencies — None. The PDF writer is built into Nexus"); `about-security.md` dòng 27 và `third-party-libraries.md` dòng 25 nói cần PDFKit (và tuỳ chọn SVG-to-PDFKit). Mâu thuẫn là thật.
- Tổng 11 dòng `CONFLICT`; một số là hai sản phẩm khác nhau (Nexus và Nexus Timeline) chứ không phải mâu thuẫn thật (vd. obfuscation, global `GraphNexus`); `showEventFolds` (timeline-js-migration so với timeline-js-events) cần kiểm chứng tiếp.
- Chi phí index (`out/index_costs.json`): 22 lời gọi, 47.434 token vào / 29.650 ra, 0,147 USD. **Chưa gồm bước page-notes** (110 lời gọi fast, đã cache từ lần chạy trước), nên số này thấp hơn chi phí thật.

## 5. Knowledge graph

724 node, 3.001 cạnh. Loại node: Symbol 266, Option 117, Page 110, Feature 57, Method 42, Value 35, Event 28, Library 28, Component 12, Section 11, Object 11, Mode 7.

| Quan hệ | Số lượng | Lớp |
|---|---|---|
| MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 | 1.242 | deterministic |
| CONFIGURED_BY 195, PART_OF 126, REQUIRES 66, DEFAULT_IS 51, ALTERNATIVE_TO 34, IGNORES 26, REPLACED_BY 17, INCOMPATIBLE_WITH 17 | 532 | llm |
| MENTIONED_IN 687, RELATED 540 | 1.227 | derived |

- **Triple bị loại:** đọc lại từ cache cả 110 phản hồi: đề xuất 532, sai ontology 0 (0%), sai evidence 0 (0%), giữ 532. Bộ lọc không loại gì vì prompt ràng buộc chặt; 96/110 trang có triple (14 trang trả mảng rỗng).
- **Triple hữu ích:** `chart.load REQUIRES GraphNexus.create` (thứ tự gọi, từ `basics-chart-basics`); các cạnh `INCOMPATIBLE_WITH`/`IGNORES` (17 và 26) trả lời câu kiểu q10; `REPLACED_BY` (17) cho câu migration q13/q14.
- **Lọt lưới:** 148/532 triple (28%) có evidence không phải trích nguyên văn mà chỉ qua ngưỡng chồng từ 70%. Ví dụ `chart.combo().combine ALTERNATIVE_TO parentId` (`basics-combos`): evidence ghép hai câu rời bằng "..." nên không phải substring nhưng vẫn qua nhờ chồng từ; kiểu thực thể cũng lệch (Method so với Option). Lưới chỉ kiểm quote có trên trang, không kiểm quote có *chứng minh* quan hệ.

## 6. GraphRAG

- **q11:** flat top-6 chứa cả 3 gold. Graph: seed là `ent:pdf export`, `ent:export`, `ent:nexus` và 3 trang BM25; subgraph 132 node / 350 cạnh; 6 trang passage chỉ chứa 1/3 gold (`pdf-export`). Dù vậy graph chấm 1.0, vì các fact trích nguồn `about-security` và `third-party-libraries`. **Recall của benchmark chỉ tính trang passage nên đánh giá thấp graph.**
- **Bỏ hub cut-off** (`HUB_DEGREE` rất lớn) trên q11: 257 node / 670 cạnh (gấp 1,9 lần), vẫn 1/3 gold trong passage; câu trả lời vẫn nêu mâu thuẫn. Chất lượng không đổi trên một câu này, nhưng ngữ cảnh dài hơn (10.340 so với 8.741 ký tự). Hub lớn nhất: "API Signatures" (bậc 183), "Map Mode" (110), "Combos" (110).

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 38% | 0% | 11.81 | 1.0 | 41 / 126 | 0.0005 | 0 |
| flat | 88% | 93% | 5.17 | 1.0 | 1057 / 74 | 0.0011 | 0 |
| agentic | 94% | 92% | 6.23 | 2.2 | 2030 / 144 | 0.0013 | 0 |
| wiki | 84% | 98% | 8.31 | 1.0 | 2633 / 65 | 0.0022 | 0 |
| graph | 74% | 76% | 7.77 | 1.0 | 2993 / 52 | 0.0024 | 0 |
| hybrid | 94% | 98% | 6.32 | 1.0 | 3217 / 67 | 0.0027 | 0 |

1. **Theo loại câu** (n nhỏ, xem `out/benchmark.md`): aggregation (n=2) flat 75%, các hệ thống khác 100% (q07: flat 0.5). Conflict (n=1, q11): wiki, graph, hybrid 100% còn flat và agentic 50% vì chọn một phía và nói "PDFKit bắt buộc". Cross_component (n=3): flat, agentic, hybrid 100%; wiki 50% (q09 từ chối nhầm, q14 0.5), graph 67%. Multi_hop (n=4): graph 50% thấp nhất. Trên nhóm multi_hop + cross_component + conflict (n=8): flat 87,5%, hybrid 93,8% (+6,3 điểm, dưới ngưỡng 15 điểm).
2. **Recall và accuracy:** recall giải thích tốt cho graph (76% recall, 74% accuracy; 6 câu sai là "The documentation does not cover this": q13, q14, q17, q18, q19, q20). Nhưng **recall = 1 mà vẫn sai**: flat q02 (từ chối nhầm dù trang `webgl` có trong ngữ cảnh), wiki q15 (0.0: `data/wiki/3d-view.md` dòng 9 có `focal` mặc định 1500 nhưng hệ thống vẫn trả "does not cover this", nên lỗi nằm ở bước chọn/dùng bài wiki chứ không phải do nén mất thông tin), hybrid q19 (0.0). Wiki có recall 98% nhưng accuracy 84% vì từ chối nhầm q09 và q15.
3. **Hoà vốn:** chi phí mỗi câu của wiki/graph/hybrid *cao hơn* flat (+0,0011/+0,0014/+0,0016 USD), nên công thức `index / (chi phí flat − chi phí hệ thống)` không có nghiệm: **không hoà vốn về chi phí**. Quy ra "chi phí cho mỗi câu đúng thêm" (25 câu): hybrid hơn flat 1,5 câu (23,5 so với 22) với chi phí thêm (0,0666 − 0,0267) + 0,2571 index ≈ 0,30 USD, tức khoảng 0,20 USD mỗi câu đúng thêm. Agentic cũng hơn 1,5 câu nhưng thêm chỉ 0,006 USD, không cần index.
4. **Kiểm tay 5 câu**: `flat q02`, `hybrid q19`, `wiki q09`, `graph q13` (đều 0.0, đều là từ chối nhầm, judge đúng) và `flat q11` (0.5, trả lời chắc chắn một phía, judge đúng): đồng ý 5/5. Thiên lệch: judge và generator cùng là `gemini-3.8-flash`, có thể ưu ái văn phong của chính nó; q12 (0.5 ở mọi hệ thống) cho thấy judge nghiêm khắc ở câu nhiều ý.

**Giới hạn:** 25 câu (nhiều loại chỉ n = 1–3), một lần chạy; judge = generator. Giá là giá thật của Gemini tại ngày chạy (`gemini-3.8-flash` 0,75/3,75 USD mỗi 1M token, tăng lên 1,50/7,50 từ 01/01/2027; `gemini-3.1-flash-lite` 0,25/1,50). Wiki/graph build hai lượt: lượt đầu bị cắt cụt do `max_tokens` nhỏ so với token suy luận (20/22 bài wiki, chỉ 41/110 trang có triple), đã build lại sau khi đặt `LLM_MIN_MAX_TOKENS=8192`; page-notes còn từ lượt đầu và không nằm trong chi phí index.

## 7b. Bonus: global summaries (`kb/community.py`)

**Cách làm** (theo Global search, arXiv:2404.16130): chiếu đồ thị ngữ nghĩa (cạnh `llm` trọng số 3 + `RELATED` trọng số 1; bỏ Page/Section/Object và cạnh cấu trúc) thành đồ thị vô hướng, chạy `networkx.community.louvain_communities(seed=42)` → 15 cộng đồng (≥ 4 nút; kích thước 54…6), mỗi cộng đồng một báo cáo do fast model viết (15 lời gọi, 0,0099 USD). Khi hỏi: BM25 chọn top-8 báo cáo, bước *map* trích ý liên quan từ từng báo cáo, bước *reduce* dùng `generate()` chung như mọi hệ thống khác. Chạy: `python -m kb.community --build`, `--eval`.

**Đo trên 2 câu `aggregation` (q07, q21)**, cùng judge và cách tính chi phí của `kb.benchmark`:

| hệ thống | q07 | q21 | trung bình | LLM calls/câu | chi phí/câu (USD) |
|---|---|---|---|---|---|
| flat | 0,5 | 1,0 | 0,75 | 1,0 | 0,0010 |
| graph | 1,0 | 1,0 | 1,00 | 1,0 | 0,0025 |
| hybrid | 1,0 | 1,0 | 1,00 | 1,0 | 0,0024 |
| global (báo cáo ≤ 120 từ) | 0,0 | 0,0 | 0,00 | 6,5 | 0,0006 |
| global (báo cáo ≤ 350 từ) | 1,0 | 0,0 | 0,50 | 6,5 | 0,0010 |

**Kết luận: global summaries không thắng ở đây; tôi không có bằng chứng nó hơn flat/graph.** Định tuyến đúng (BM25 chọn đúng báo cáo "Graph Centrality…" cho q07 và "WebGL and Canvas Rendering Modes" cho q21), nhưng báo cáo là bản tóm tắt nên mất chi tiết: với 120 từ báo cáo chỉ nói có tuỳ chọn `directed`, bước map không trích được thông tin nào và hệ thống trả "does not cover this" (0/0); với 350 từ q07 đúng (nêu Betweenness/PageRank dùng `directed`, EigenCentrality bỏ qua hướng) nhưng q21 vẫn 0 vì danh sách ngôn ngữ không được hỗ trợ là chi tiết trên *một* trang, không phải chủ đề của cộng đồng. Hai câu `aggregation` của bộ này thực chất là "gom nhiều mục trong một trang", không phải câu bao quát toàn corpus, nên là trường hợp không có lợi cho global search; loại câu hợp là kiểu "các chủ đề chính của tài liệu là gì". Giới hạn: n = 2, một lần chạy, một seed Louvain, chiều dài báo cáo (120/350 từ) là tham số tôi thử sau khi thấy kết quả 120 từ nên 350 từ đã được chỉnh theo chính hai câu này, không nên coi là con số tổng quát.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **agentic RAG trên chunk BM25 theo heading** vì nó đạt accuracy cao nhất cùng hybrid (94%) với chi phí thêm chỉ 0,006 USD cho 25 câu và không cần index tốn kém, trong khi graph/hybrid phải trả thêm 0,26 USD cho index (khoảng 0,20 USD mỗi câu đúng thêm). Tôi sẽ thêm lớp wiki hoặc kiểm tra mâu thuẫn chỉ khi cần phát hiện tài liệu tự mâu thuẫn như q11, nơi chỉ wiki, graph và hybrid làm đúng, và sẽ ép hệ thống nêu rõ khi nguồn mâu thuẫn. Kết luận này dựa trên 25 câu và một lần chạy nên cần kiểm chứng lại trên bộ câu hỏi lớn hơn."*
