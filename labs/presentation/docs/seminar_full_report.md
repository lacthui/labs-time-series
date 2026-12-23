# **Mô hình Ngôn ngữ Lớn cho Dữ liệu Chuỗi Thời Gian (LLMs for Time Series): Lý thuyết, Kiến trúc, Phản biện Thực nghiệm và Ứng dụng Đa phương thức**

Báo cáo chuyên đề này tổng hợp trọn vẹn chủ đề **Mô hình Ngôn ngữ Lớn cho Dữ liệu Chuỗi Thời Gian (LLMs for Time Series)** theo đúng cấu trúc 7 phần chuẩn seminar học thuật (Đặt vấn đề, Giải thích khái niệm và phương pháp, Lý do ra đời, Ví dụ minh họa kiến trúc, Ưu–nhược điểm và tiêu chí lựa chọn, Demo so sánh hiệu năng, Câu hỏi thảo luận) kèm danh mục tài liệu tham khảo đã kiểm chứng từ các hội nghị và tạp chí uy tín giai đoạn 2023–2026 (NeurIPS, ICLR, ICML, IJCAI, VLDB, JAMIA). Vì môi trường hiện tại không hỗ trợ xuất trực tiếp tệp nhị phân .docx, toàn bộ bản thảo được trình bày theo định dạng học thuật chuẩn với hệ thống tiêu đề phân cấp, bảng biểu và trích dẫn nhất quán để bạn sao chép trực tiếp vào Microsoft Word hoặc chuyển đổi sang .docx qua Pandoc mà không cần biên tập lại bố cục.  
Luận điểm xuyên suốt của chuyên đề được xây dựng từ việc đối chiếu trực tiếp giữa các công trình đề xuất phương pháp mới và các nghiên cứu phản biện độc lập. Trên bài toán **dự báo thuần số học**, việc tái sử dụng các Mô hình Ngôn ngữ Lớn văn bản (Text LLMs như GPT, Llama, Qwen) bộc lộ nghịch lý chi phí–hiệu năng rõ rệt: các thí nghiệm cắt bỏ lõi LLM tại NeurIPS 2024 cho thấy kiến trúc không chứa LLM vẫn vượt qua bản gốc trong phần lớn bài toán chuẩn với thời gian huấn luyện và quy mô tham số nhỏ hơn hàng trăm đến hàng nghìn lần1. Ngược lại, giá trị khác biệt thực sự của LLMs nằm ở **dự báo có hỗ trợ ngữ cảnh (Context-Aided Forecasting)** và **hiểu biết–hỏi đáp chuỗi thời gian đa phương thức (TSQA)**, nơi các mô hình thuần số không thể tiếp nhận tin tức hay sự kiện ngoại sinh—giúp giảm sai số MSE trung bình trên 15%–20% (tới 40% ở các miền giàu văn bản) trên chuẩn Time-MMD3, giảm 66,4% sai số RCRPS trên chuẩn Context is Key5, và cải thiện 46,0% độ chính xác căn chỉnh cùng 25,8% năng lực suy luận trên ChatTS6.  
Trong chương trình học tách bạch hai nhóm đề tài là **Mô hình Nền tảng Chuỗi Thời Gian (Time-Series Foundation Models — TSFMs)** và **LLMs for Time Series**, chuyên đề này tập trung chuyên sâu vào nhánh tận dụng và căn chỉnh các **LLM văn bản tiền huấn luyện**, đồng thời vạch rõ ranh giới kỹ thuật và hiệu năng với nhóm TSFMs thuần số (như Chronos, TimesFM, Moirai) để bảo đảm tính độc lập nội dung giữa các nhóm báo cáo8.

## **1\. Đặt vấn đề (Define Problem → Design)**

### **1.1. Định nghĩa hình thức bài toán**

Dữ liệu chuỗi thời gian (Time Series) là tập hợp các quan sát tuần tự theo thời gian, có thể lấy mẫu đều hoặc không đều (phát sinh dữ liệu khuyết thiếu), ở dạng đơn biến hoặc đa biến, xuất hiện rộng rãi trong y tế, tài chính, năng lượng, khí tượng, giao thông và vận hành hạ tầng công nghệ thông tin (AIOps)6. Khi ứng dụng Mô hình Ngôn ngữ Lớn vào chuỗi thời gian, phạm vi bài toán mở rộng từ dự báo số học cổ điển sang ba bài toán hình thức cốt lõi:

> 1. **Dự báo thuần số học (Unimodal Time Series Forecasting):** Cho chuỗi lịch sử ![image1](../report/assets/fig_01.png) với ![image2](../report/assets/fig_02.png) biến và cửa sổ nhìn lại (lookback window) độ dài ![image3](../report/assets/fig_03.png), mục tiêu là ước lượng giá trị hoặc phân phối xác suất của chuỗi tương lai ![image4](../report/assets/fig_04.png) trên chân trời dự báo ![image5](../report/assets/fig_05.png), tức ước lượng phân phối ![image6](../report/assets/fig_06.png)14.  
> 2. **Dự báo có hỗ trợ ngữ cảnh (Context-Aided / Multimodal Forecasting):** Ngoài chuỗi lịch sử số ![image7](../report/assets/fig_07.png), mô hình tiếp nhận thêm ngữ cảnh bổ trợ ![image8](../report/assets/fig_08.png) dưới dạng ngôn ngữ tự nhiên (tin tức, lịch sự kiện, quy luật vật lý, báo cáo chuyên gia hoặc ràng buộc vận hành) được căn chỉnh theo thời gian. Mục tiêu chuyển sang ước lượng phân phối có điều kiện14:  
>    ![image9](../report/assets/fig_09.png)  
> 3. **Hiểu biết, suy luận và hỏi đáp chuỗi thời gian (Time Series Question Answering — TSQA):** Cho tập chuỗi thời gian đa biến có độ dài linh hoạt ![image10](../report/assets/fig_10.png) (với ![image11](../report/assets/fig_11.png)) và câu hỏi ngôn ngữ tự nhiên ![image12](../report/assets/fig_12.png), mô hình ![image13](../report/assets/fig_13.png) phân tích đặc trưng hình thái, tương quan liên biến và tạo ra câu trả lời văn bản ![image14](../report/assets/fig_14.png)17:  
>    ![image15](../report/assets/fig_15.png)

### **1.2. Giới hạn của các phương pháp truyền thống**

Trước khi LLM xuất hiện, phân tích chuỗi thời gian dựa trên ba lớp phương pháp chính: mô hình thống kê (ARIMA, SARIMA, Exponential Smoothing), học máy dạng bảng (Linear Regression, Random Forest, XGBoost trên đặc trưng trễ) và học sâu chuyên biệt (RNN/LSTM, CNN như TimesNet, Transformer như PatchTST, iTransformer)9. Dù đạt hiệu quả cao khi được huấn luyện đầy đủ trên từng tập dữ liệu sạch, các phương pháp này gặp bốn rào cản cấu trúc lớn.  
Thứ nhất là **tính chuyên biệt hẹp và khả năng tổng quát đa miền hạn chế**: các mô hình truyền thống và mạng học sâu thường phải thiết kế và huấn luyện lại từ đầu cho từng tập dữ liệu, từng tác vụ và từng chân trời dự báo; sự khác biệt mạnh về quy luật biến động giữa các lĩnh vực (như biến động ngắn hạn liên tục của thị trường tài chính so với tiến triển chậm theo ngày của nhiệt độ khí tượng) khiến mô hình khó chuyển giao chéo16. Thứ hai là **sự phụ thuộc dữ liệu trong miền**: mạng nơ-ron sâu dễ quá khớp (overfitting) trong bối cảnh khan hiếm dữ liệu hoặc khởi đầu lạnh (few-shot/zero-shot), khi chuỗi mới chỉ có rất ít điểm quan sát lịch sử16. Thứ ba là **tính "mù ngữ cảnh" trước tín hiệu ngoại sinh phi cấu trúc**: mô hình thuần số chỉ đọc được ![image7](../report/assets/fig_07.png) và không thể khai thác tri thức văn bản bên ngoài—chẳng hạn thông báo một trạm ATM ngừng hoạt động khiến lượng rút tiền về 0, dự báo hiện tượng thời tiết cực đoan làm tăng vọt phụ tải điện, hay tin tức kinh tế vĩ mô làm đảo chiều xu hướng14. Thứ tư là **hạn chế tương tác và giải thích**: đầu ra thuần số hoặc nhãn phân loại đòi hỏi chuyên gia miền diễn giải thủ công thay vì cung cấp lập luận trực quan bằng ngôn ngữ tự nhiên cho người ra quyết định11.

### **1.3. Từ bài toán đến thiết kế hệ thống (Problem → Design)**

Để khai thác LLM giải quyết các nút thắt nêu trên, nhà thiết kế phải vượt qua thách thức trung tâm mang tên **khoảng cách phương thức (modality gap)**18. LLMs được tiền huấn luyện trên kho văn bản rời rạc mà mỗi token đều mang mật độ ngữ nghĩa rõ ràng; trái lại, chuỗi thời gian là tín hiệu số liên tục, thưa ngữ nghĩa ở mức từng điểm đơn lẻ (semantic sparsity), mang tính không dừng (non-stationary) và pha trộn đa dạng thành phần tần số từ dao động ngắn hạn đến xu hướng dài hạn9.  
Từ yêu cầu khắc phục khoảng cách phương thức, thiết kế một hệ thống LLMs for Time Series phải giải quyết ba quyết định kiến trúc liên hoàn: (1) chọn cách **biểu diễn đầu vào** (chuyển số thành chuỗi ký tự văn bản hay chia mảng thành patch rồi chiếu vào không gian vector ẩn)17; (2) chọn **chiến lược căn chỉnh trọng số** (đóng băng hoàn toàn lõi LLM, chỉ tinh chỉnh lớp chuẩn hóa/adapter, hay huấn luyện căn chỉnh nội tại bằng dữ liệu đa phương thức)12; và (3) chọn **cơ chế tích hợp ngữ cảnh và xuất kết quả** (tự hồi quy sinh token số, chiếu tuyến tính đầu ra, hay dùng tác nhân LLM phản tư và gọi công cụ)13.

## **2\. Giải thích khái niệm và phương pháp (What & Difference From?)**

### **2.1. Định nghĩa và phân tách ranh giới với TSFMs cùng các phương pháp truyền thống**

**LLMs for Time Series** là hướng tiếp cận tái sử dụng hoặc căn chỉnh các Mô hình Ngôn ngữ Lớn đã tiền huấn luyện trên văn bản tự nhiên (như GPT-2, GPT-3, GPT-4, LLaMA-2/3, Qwen2.5) làm bộ xử lý trung tâm hoặc mô-đun tăng cường ngữ nghĩa cho các tác vụ chuỗi thời gian12.  
Trong học thuật và thực tiễn, hướng tiếp cận này cần được phân tách rạch ròi với **Mô hình Nền tảng Chuỗi Thời Gian (Time-Series Foundation Models — TSFMs)** như Amazon Chronos / Chronos-2, Google TimesFM 2.5/3.0, Salesforce Moirai 2.0 hay Timer10. Dù cả hai đều dùng kiến trúc Transformer và hướng tới năng lực dự báo zero-shot, TSFMs được tiền huấn luyện từ đầu trên các kho dữ liệu chuỗi số quy mô lớn (thực tế và tổng hợp) để học trực tiếp ngôn ngữ của chuỗi số, thay vì mượn trọng số từ mô hình văn bản8. Bảng sau đối chiếu ranh giới giữa năm thế hệ phương pháp trong chương trình học:

| Tiêu chí so sánh | Mô hình Thống kê (ARIMA, SARIMA, ETS) | Machine Learning (XGBoost, RF, Linear) | Deep Learning chuyên biệt (LSTM, DLinear, PatchTST, iTransformer) | Time-Series Foundation Models — TSFMs (Chronos-2, TimesFM, Moirai) | Text LLMs for Time Series (LLMTime, GPT4TS, Time-LLM, ChatTS) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **Bản chất tiền huấn luyện** | Không tiền huấn luyện; ước lượng tham số cho từng chuỗi riêng lẻ22 | Không tiền huấn luyện; học có giám sát trên bảng đặc trưng trễ | Huấn luyện từ đầu trên từng tập dữ liệu đích23 | Tiền huấn luyện từ đầu trên tập chuỗi số đa miền và dữ liệu tổng hợp30 | Kế thừa trọng số LLM tiền huấn luyện trên kho văn bản khổng lồ (GPT, Llama, Qwen)12 |
| **Quy mô tham số & Độ trễ** | Rất nhỏ (vài đến vài chục tham số); mili-giây | Nhỏ–trung bình; mili-giây | Nhỏ–trung bình (vài trăm nghìn đến vài triệu); ước lượng \~10–100 ms2 | Trung bình (hàng chục đến vài trăm triệu); ước lượng \~50–500 ms32 | Rất lớn (85M–405B tham số); chi phí GPU và độ trễ cao hơn nhiều bậc1 |
| **Năng lực Zero-shot / Few-shot thuần số** | Không cần tập huấn luyện lớn nhưng không chuyển giao đa miền | Kém khi chuỗi ngắn, dễ quá khớp | Hạn chế ở zero-shot; cần dữ liệu trong miền21 | Rất mạnh trên chuỗi có xu hướng và mùa vụ rõ30 | Khả thi nhưng thiếu ổn định trên số thuần túy, nhạy cảm với nhiễu1 |
| **Tích hợp ngữ cảnh văn bản (Tin tức, sự kiện)** | Không hỗ trợ | Phải mã hóa đặc trưng thủ công | Không hỗ trợ trực tiếp15 | Chủ yếu thuần số (không đọc văn bản tự do)5 | **Thế mạnh cốt lõi:** Tích hợp trực tiếp tin tức, luật miền và lịch sự kiện3 |
| **Giải thích & Hỏi đáp (TSQA)** | Giải thích được tham số thống kê, không hội thoại | Đánh giá độ quan trọng đặc trưng | Hộp đen; không tương tác ngôn ngữ | Hộp đen; xuất giá trị hoặc phân vị | **Vượt trội:** Suy luận nguyên nhân, giải thích bất thường bằng ngôn ngữ tự nhiên7 |

### **2.2. Phân loại bốn nhóm phương pháp ứng dụng LLM văn bản**

Tổng hợp từ các khảo sát của Zhang và cộng sự (IJCAI 2024\)13, Jin và cộng sự (ICML 2024\)12 và khung ba ranh giới căn chỉnh (Injective, Bridging, Internal Alignment) của Li và cộng sự (2025)18, các phương pháp tận dụng LLM văn bản cho chuỗi thời gian được tổ chức thành bốn nhánh kiến trúc theo mức độ tích hợp tăng dần từ đóng băng thuần túy đến căn chỉnh nội tại:

> 1. **Prompt trực tiếp / Tuần tự hóa văn bản (Direct Prompting / Text Serialization — *Injective Alignment*):** Luồng xử lý đi từ *Chuỗi số thô → Chuẩn hóa và tách chữ số thành văn bản → Lõi LLM đóng băng hoàn toàn → Tự hồi quy sinh chuỗi dự báo*. Nhánh này không chỉnh sửa kiến trúc hay trọng số mạng (tiêu biểu: *PromptCast*, *LLMTime*, *Direct Prompt* trên chuẩn *CiK*)13.  
> 2. **Tinh chỉnh một phần trên lõi đóng băng (Partial Fine-Tuning / Adapter — *Bridging Alignment*):** Luồng xử lý đi từ *Mảng chuỗi số (Patches) → Lớp nhúng đầu vào và nhúng vị trí (huấn luyện) → Lõi LLM đóng băng tầng Self-Attention/FFN, chỉ mở khóa LayerNorm hoặc LoRA → Lớp chiếu đầu ra (huấn luyện)*. Cách tiếp cận này tận dụng hạ tầng biểu diễn sẵn có với chi phí tinh chỉnh gọn nhẹ (tiêu biểu: *One Fits All / GPT4TS*, *LLM4TS*, *AutoTimes*)18.  
> 3. **Tái lập trình liên phương thức (Cross-Modal Reprogramming — *Bridging Alignment*):** Luồng xử lý đi từ *Mảng chuỗi số kèm Prompt ngữ cảnh → Lớp chú ý chéo ánh xạ sang tập từ khóa mẫu (huấn luyện) → Lõi LLM đóng băng 100% → Lớp chiếu dự báo (huấn luyện)*. Nhánh này dịch đặc trưng số sang không gian từ vựng để kích hoạt lõi LLM mà không chạm tới bất kỳ trọng số nào của mô hình gốc (tiêu biểu: *Time-LLM*, *TEST*, *S2IP-LLM*)18.  
> 4. **Hệ thống Đa phương thức bản địa & LLM Agent (Native TS-MLLM & Agentic Systems — *Internal Alignment & Tool-Use*):** Luồng xử lý đi từ *Chuỗi đa biến song song câu hỏi/ngữ cảnh văn bản → Bộ mã hóa chuỗi chuyên biệt (như MLP 5 tầng) ghép mức token đúng vị trí → LLM được tinh chỉnh căn chỉnh và SFT (hoặc Agent kết hợp công cụ truy xuất/dự báo) → Câu trả lời suy luận hoặc dự báo có điều kiện*. Nhánh này coi chuỗi thời gian là một phương thức bản địa ngang hàng văn bản (tiêu biểu: *ChatTS*, *ChatTime*, *MM-TSFlib / Time-MMD*, *From News to Forecast*, *TrafficGPT*)4.

## **3\. Tại sao phương pháp này ra đời? (Why)**

### **3.1. Thế hệ mô hình thứ tư và các năng lực nổi trội**

Trong bài báo định vị tại ICML 2024, Jin và cộng sự khái quát sự tiến hóa của phân tích chuỗi thời gian qua bốn thế hệ: (1) mô hình thống kê, (2) mạng nơ-ron sâu, (3) mô hình tiền huấn luyện chuyên biệt và (4) mô hình lấy LLM làm trung tâm22. Động lực chính thúc đẩy bước chuyển sang thế hệ thứ tư là kỳ vọng khai thác những **năng lực nổi trội (emergent abilities)** chỉ xuất hiện khi mô hình ngôn ngữ đạt quy mô hàng tỷ tham số12. Ba năng lực được cộng đồng đặc biệt chú trọng gồm: **học trong ngữ cảnh (In-Context Learning)** cho phép suy diễn quy luật từ vài ví dụ trong prompt mà không cần huấn luyện lại; **tuân theo chỉ dẫn (Instruction Following)** kết hợp tri thức thường thức về kinh tế, thời tiết, xã hội để lý giải tác động sự kiện; và **thống nhất đa tác vụ** nhằm thay thế nhiều mô hình rời rạc bằng một giao diện duy nhất12.

### **3.2. Cơ sở lý thuyết, thực nghiệm ban đầu và giới hạn lý thuyết**

Để lý giải câu hỏi cốt lõi vì sao một mô hình học từ văn bản có thể xử lý tín hiệu số liên tục, các nghiên cứu tiên phong đưa ra ba cơ sở chính. Thứ nhất, từ góc độ lý thuyết thông tin xem mô hình hóa ngôn ngữ là bài toán nén chuỗi phổ quát (*Language Modeling is Compression*, Delétang et al., 2023), Gruver và cộng sự (NeurIPS 2023\) lập luận rằng cơ chế dự đoán token tự hồi quy sở hữu thiên kiến ưu tiên các quy luật tạo sinh đơn giản (simplicity bias), không phụ thuộc vào ngữ pháp tiếng Anh mà dựa trên năng lực ngoại suy mẫu chung—qua đó mô tả được cả phân phối bất đối xứng, đa đỉnh lẫn đuôi nặng thường gặp trong chuỗi thời gian27.  
Thứ hai, về mặt biểu diễn toán học, Yun và cộng sự (2019) chứng minh kiến trúc Transformer có khả năng xấp xỉ phổ quát mọi hàm ánh xạ chuỗi–sang–chuỗi liên tục trên miền compact25. Đi sâu hơn vào trọng số tiền huấn luyện, Zhou và cộng sự (*One Fits All*, NeurIPS 2023\) chỉ ra mối liên hệ lý thuyết giữa cực tiểu hóa gradient tầng Self-Attention của mô hình ngôn ngữ tiền huấn luyện với **Phân tích thành phần chính (Principal Component Analysis — PCA)**, gợi ý rằng các tầng chú ý đóng băng đóng vai trò bộ trích xuất đặc trưng phổ quát liên phương thức; song song đó, Gurnee và Tegmark (2023) ghi nhận bằng chứng thực nghiệm rằng LLM tự hình thành các biểu diễn tuyến tính đa tỷ lệ về không gian và thời gian trong không gian ẩn25.  
Tuy vậy, nền tảng lý thuyết cho sự cộng hưởng giữa LLM và dữ liệu số vẫn còn khoảng trống lớn25. Một phân tích sau đó chỉ ra chính giới hạn từ mối liên hệ PCA của *One Fits All*: vì tầng Self-Attention vận hành gần với phép biến đổi trực giao kiểu PCA, bản thân mô hình ngôn ngữ đóng băng không thể tự động phân rã chính xác thành phần xu hướng và thành phần mùa vụ vốn mang tính không trực giao nếu thiếu can thiệp kiến trúc41. Như sẽ đối chiếu ở Mục 6, nhận định này tương đồng chặt chẽ với các kết quả phản biện thực nghiệm năm 20241.

### **3.3. Nhu cầu chuyển dịch từ TSA sang TSQA và dân chủ hóa dự báo**

Bên cạnh động lực thuật toán, sự ra đời của LLMs for Time Series còn bắt nguồn từ nhu cầu chuyển dịch thực tiễn: từ **Phân tích chuỗi thời gian hướng chuyên gia (Expert-driven TSA)** sang **Hỏi đáp và dự báo có hỗ trợ ngữ cảnh hướng người dùng (User-driven TSQA & Context-Aided Forecasting)**14. Trong vận hành doanh nghiệp, nhiều nhà hoạch định chính sách, quản trị chuỗi cung ứng hay kỹ sư hệ thống sở hữu tri thức nghiệp vụ quý giá bằng ngôn ngữ tự nhiên nhưng không có công cụ mã hóa tri thức đó vào ARIMA hay LSTM; LLMs mở ra giao diện tự nhiên giúp kết nối trực tiếp hai nguồn thông tin này7.

## **4\. Ví dụ minh họa kiến trúc và cơ chế hoạt động (Architecture, Parameters/Models, How It Works)**

### **4.1. LLMTime (Gruver et al., NeurIPS 2023\) — Prompt trực tiếp và Dự báo xác suất**

**Mô hình nền và tư duy cốt lõi:** *LLMTime* không huấn luyện hay thay đổi bất kỳ trọng số nào; phương pháp mã hóa trực tiếp chuỗi thời gian liên tục thành chuỗi ký tự chữ số để chuyển dự báo thành tác vụ sinh văn bản tự hồi quy ![image16](../report/assets/fig_16.png) trên các mô hình như **GPT-3** (text-davinci-003), **LLaMA-2** (đến bản 70B) và đối chứng với **GPT-4**27.  
**Cơ chế hoạt động 4 bước:**

> 1. **Chuẩn hóa có chủ đích (Rescaling):** Chuỗi số được co giãn bằng hai siêu tham số α và β để không lãng phí token vào các hàng chữ số thừa (mặc định khuyến nghị α \= 0,95, β \= 0,3, basic=False; hoặc α \= 0,99, β \= 0,3 cho LLaMA-2 70B với temperature=1.0, nucleus=0.9; với chuỗi đối xứng quanh 0 như sóng sin thì đặt basic=True để tránh dịch trục; công thức toán học chi tiết của phép co giãn nằm ở Phụ lục A.1 của bài báo gốc)43. Tác giả cố ý tránh chia chuẩn hóa theo giá trị cực đại (max scaling) để mô hình nhìn thấy một tỷ lệ nhỏ (![image17](../report/assets/fig_17.png)) các điểm có sự thay đổi số chữ số, nhờ đó giữ được năng lực ngoại suy ra giá trị lớn hơn lịch sử đã quan sát27.  
> 2. **Tách token từng chữ số (Digit-Level Tokenization):** Do bộ tách từ BPE của GPT-3 cắt số thành các mảnh không đồng đều theo tần suất (ví dụ 42235630 bị chẻ thành nhiều cụm bất quy tắc), LLMTime chèn khoảng trắng giữa mọi chữ số để đảm bảo mỗi chữ số là đúng một token, dùng dấu phẩy (,) phân tách bước thời gian và bỏ dấu thập phân bằng cách cố định độ chính xác (ví dụ 2 chữ số thập phân)42. Chi tiết kỹ thuật cực kỳ quan trọng là hiệu ứng phụ thuộc tokenizer: thêm khoảng trắng cải thiện rõ rệt GPT-3 nhưng lại **gây hại cho LLaMA-2**, vì tokenizer của LLaMA vốn đã mặc định tách riêng từng chữ số42.  
> 3. **Lấy mẫu tự hồi quy và xử lý dữ liệu khuyết:** Sử dụng temperature scaling, logit bias và nucleus sampling để tạo nhiều quỹ đạo tương lai nhằm ước lượng độ bất định, đồng thời tiếp nhận tự nhiên dữ liệu khuyết thiếu dưới dạng ký tự văn bản27.  
> 4. **Chuyển đổi mật độ xác suất liên tục:** Từ xác suất rời rạc của từng chuỗi ![image18](../report/assets/fig_18.png) chữ số trong cơ số ![image19](../report/assets/fig_19.png), mô hình đặt hỗn hợp các phân phối đều rời nhau trên từng khoảng bin để tạo mật độ liên tục ![image20](../report/assets/fig_20.png) và đánh giá phân phối dự báo bằng độ đo NLL và **CRPS** (Continuous Ranked Probability Score)27:  
>    ![image21](../report/assets/fig_21.png)  
>    trong đó ![image22](../report/assets/fig_22.png) là hàm phân phối tích lũy thực nghiệm từ các mẫu dự báo và ![image23](../report/assets/fig_23.png) là hàm chỉ thị44.

**Nghịch lý quy mô và RLHF:** Trên bộ dữ liệu Darts (*AirPassengers, AusBeer, GasRateCO2, MonthlyMilk, Sunspots, Wine, Wooly, HeartRate*), LLMTime chạy trên GPT-3 và LLaMA-2 70B vượt PromptCast và nhiều baseline truyền thống về NLL và CRPS42. Tuy nhiên, **GPT-4 lại có sai số CRPS cao hơn đáng kể so với GPT-3**, và các bản LLaMA-2 tinh chỉnh hội thoại (chat-tuned) thường kém hơn bản gốc (base)—nhóm tác giả nhận định nguyên nhân có thể xuất phát từ thay đổi cách tách token số của GPT-4 và sự suy giảm độ hiệu chỉnh bất định do căn chỉnh hậu huấn luyện như RLHF (lưu ý nhóm tác giả coi RLHF là giả thuyết giải thích hợp lý chứ chưa khẳng định là nguyên nhân duy nhất)42.

### **4.2. One Fits All / GPT4TS (Zhou et al., NeurIPS 2023 Spotlight) — Đóng băng lõi và Tinh chỉnh LayerNorm**

*One Fits All* (còn gọi là *GPT4TS*) chuyển hướng từ đầu vào văn bản sang đầu vào không gian nhúng trên mô hình **GPT-2** tiền huấn luyện (thường sử dụng 6 tầng Transformer đầu tiên; tổng quy mô khoảng 85–86 triệu tham số trong các thực nghiệm chuẩn)2. Kiến trúc chia chuỗi đầu vào thành các mảng (patches), chiếu vào không gian ẩn của GPT-2, **đóng băng hoàn toàn tầng Self-Attention và Feed-Forward Network (FFN)** để bảo toàn tri thức cấu trúc, và chỉ huấn luyện các lớp chuẩn hóa **LayerNorm**, nhúng vị trí cùng lớp chiếu tuyến tính đầu vào/đầu ra21. Nhờ vậy, một khung xương thống nhất có thể phục vụ đồng thời bốn bài toán chuỗi thời gian (dự báo, phân loại, phát hiện bất thường và điền khuyết) và trở thành cơ sở mã nguồn cho nhiều công trình kế nhiệm như Time-LLM46.

### **4.3. Time-LLM (Jin et al., ICLR 2024\) — Tái lập trình liên phương thức và Prompt-as-Prefix**

*Time-LLM* giữ nguyên 100% trọng số của một LLM kích thước lớn (mặc định **Llama-7B** với khoảng 6.642–6.652 triệu tổng tham số trong các đánh giá độc lập; mã nguồn mở rộng hỗ trợ thêm GPT-2 và BERT) và không chỉnh sửa bất kỳ tầng nội tại nào của mô hình ngôn ngữ2. Cơ chế vận hành gồm bốn khối nối tiếp:

> 1. **Chuẩn hóa và Chia mảng (Input Patching):** Mỗi chuỗi đơn biến chuẩn hóa ![image24](../report/assets/fig_24.png) được cắt thành ![image25](../report/assets/fig_25.png) mảng liên tiếp ![image26](../report/assets/fig_26.png) với độ dài mảng ![image27](../report/assets/fig_27.png) và bước trượt ![image28](../report/assets/fig_28.png)21:  
>    ![image29](../report/assets/fig_29.png)  
>    Theo trích lục bảng cấu hình thực nghiệm của bài báo, các thiết lập phổ biến gồm độ dài mảng 16 và bước trượt 8 cho dự báo dài hạn (với cửa sổ nhìn lại 512, hoặc 96 cho tập ILI), và độ dài mảng 32, bước trượt 8 cho dự báo ngắn hạn M426.  
> 2. **Tái lập trình mảng qua Từ khóa mẫu (Patch Reprogramming):** Thay vì cho mảng số chú ý trực tiếp trên toàn bộ bảng từ vựng ![image30](../report/assets/fig_30.png) rất lớn, Time-LLM dùng phép chiếu tuyến tính để trích xuất tập nhỏ **từ khóa mẫu (text prototypes)** ![image31](../report/assets/fig_31.png) (![image32](../report/assets/fig_32.png))21. Lớp Multi-Head Cross-Attention lấy các mảng chuỗi số làm truy vấn và tập từ khóa mẫu làm khóa/giá trị để ánh xạ đặc trưng số sang biểu diễn ngôn ngữ tương thích với lõi Llama-7B21.  
> 3. **Chèn tiền tố ngữ cảnh (Prompt-as-Prefix — PaP):** Ghép một prompt khai báo ở ngay phía trước các mảng đã tái lập trình, chứa ba thành phần: bối cảnh tập dữ liệu và tri thức miền, chỉ dẫn tác vụ, và thống kê mô tả đầu vào (xu hướng, độ trễ) để định hướng quá trình biến đổi bên trong LLM21.  
> 4. **Chiếu đầu ra (Output Projection):** Phần biểu diễn tương ứng với các mảng thời gian sau khi đi qua lõi LLM đóng băng được làm phẳng và chiếu tuyến tính sang chuỗi dự báo ![image33](../report/assets/fig_33.png)21.

*Hướng phát triển tự hồi quy — AutoTimes (Liu et al., NeurIPS 2024):* Nhằm khắc phục hạn chế của lớp chiếu một bước trong Time-LLM và khai thác đúng kiến trúc decoder-only tự hồi quy, **AutoTimes** chiếu từng phân đoạn chuỗi thời gian vào không gian embedding của token ngôn ngữ, bổ sung nhúng nhãn thời gian văn bản (textual timestamps) để căn chỉnh đa biến, và sinh dự báo đa bước tự hồi quy với chỉ 0,1% tham số huấn luyện—hỗ trợ linh hoạt độ dài cửa sổ nhìn lại và chân trời dự báo37.

### **4.4. ChatTS (Xie et al., PVLDB 2025\) và Các hệ thống Đa phương thức / Agent (2024–2026)**

Bước tiến quan trọng nhất giai đoạn 2024–2026 là dịch chuyển từ ép LLM dự báo số đơn thuần sang xây dựng mô hình đa phương thức bản địa và tác nhân suy luận gắn với ngữ cảnh thực tế.  
**ChatTS (Xie et al., PVLDB 2025\)** là mô hình ngôn ngữ lớn đa phương thức bản địa (TS-MLLM) đầu tiên nhận đầu vào chuỗi thời gian đa biến có độ dài linh hoạt cho bài toán hiểu và suy luận (chẳng hạn chẩn đoán sự cố AIOps), huấn luyện trên xương sống **Qwen2.5-14B-Instruct** (công bố cả phiên bản lượng tử hóa GPTQ-4Bit chạy qua vLLM với API tương thích OpenAI)7. Thay vì gộp toàn bộ văn bản ở đầu câu như Time-LLM, ChatTS chia từng chuỗi biến thành mảng, mã hóa qua mạng **MLP 5 tầng** vào không gian embedding văn bản, rồi thực hiện **nối ghép mức token theo đúng vị trí của từng chuỗi biến giữa các từ ngữ mô tả xung quanh**—nhờ đó giữ nguyên liên kết ngữ nghĩa giữa tên chỉ số và dữ liệu số trong bối cảnh đa biến17. Để giải quyết bài toán mất độ lớn tuyệt đối khi chuẩn hóa Min–Max về \[0, 1\] (khiến mô hình không trả lời được các câu hỏi thống kê như giá trị đỉnh CPU tại thời điểm t), ChatTS đưa ra cơ chế **Chuẩn hóa bảo toàn giá trị (Value-Preserved Time Series Normalization)**: chuẩn hóa 0–1 cho bộ mã hóa nhưng ghi trực tiếp hai tham số Value Scaling và Value Offset vào prompt văn bản để tận dụng năng lực hiểu số của LLM17. Do khan hiếm dữ liệu cặp chuỗi–văn bản thực tế, toàn bộ quá trình huấn luyện hai giai đoạn (căn chỉnh quy mô lớn và tinh chỉnh có giám sát SFT) được thực hiện bằng quy trình sinh dữ liệu tổng hợp theo thuộc tính kết hợp thuật toán **Time Series Evol-Instruct (TSEvol)**7.  
**MM-TSFlib trên chuẩn Time-MMD (Liu et al., NeurIPS 2024\)** theo đuổi kiến trúc hợp nhất song song không phụ thuộc mô hình (model-agnostic): chuỗi số được xử lý bởi bất kỳ mô hình dự báo TSF nào (PatchTST, iTransformer, DLinear, Informer...), còn dữ liệu văn bản (báo cáo và kết quả tìm kiếm đã được LLM lọc nhiễu, tách bạch giữa *sự thật lịch sử* và *nhận định dự báo*, gắn mốc thời gian nhị phân) đi qua một LLM mã nguồn mở đóng băng (mặc định GPT-2-Small) cùng lớp pooling và projection trước khi hợp nhất cuối–đến–cuối3.  
**From News to Forecast (Wang et al., NeurIPS 2024\)** giới thiệu kiến trúc tác nhân suy luận có **vòng lặp phản tư (Iterative Reflection)**: ở mỗi vòng tinh chỉnh, tác nhân dùng prompt ba pha để (1) lọc tin tức có tác động ngắn hạn và dài hạn theo logic hiện hành, (2) kết hợp chuỗi số cùng tin tức để dự báo và đối chiếu sai số trên tập thẩm định, và (3) tự phản tư phát hiện tin tức quan trọng đã bỏ sót để cập nhật quy tắc chọn tin cho vòng kế tiếp24.

### **4.5. Bảng tổng hợp thông số kỹ thuật các kiến trúc tiêu biểu**

| Công trình & Hội nghị | Phương pháp | Mô hình nền (Backbone) | Cơ chế cập nhật tham số | Xử lý đầu vào & Ngữ cảnh | Bài toán chính |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **LLMTime** (NeurIPS 2023\)27 | Prompt trực tiếp | GPT-3, LLaMA-2 (đến 70B), GPT-4 | 0% cập nhật (Zero-shot hoàn toàn) | Chuẩn hóa (α, β), tách chữ số bằng khoảng trắng (GPT-3), bin mật độ liên tục | Dự báo xác suất zero-shot |
| **One Fits All / GPT4TS** (NeurIPS 2023\)2 | Tinh chỉnh một phần | GPT-2 (6 tầng đầu; tổng \~85–86M) | Khóa Self-Attention & FFN; chỉ tinh chỉnh LayerNorm, nhúng vị trí và lớp chiếu | Chia mảng (patching) \+ nhúng vị trí | Dự báo, phân loại, bất thường, điền khuyết |
| **Time-LLM** (ICLR 2024\)2 | Tái lập trình liên phương thức | Llama-7B (tổng \~6.642–6.652M; hỗ trợ GPT-2, BERT) | Khóa 100% LLM; chỉ huấn luyện lớp tái lập trình và lớp chiếu | Patching \+ Cross-attention với V' từ khóa mẫu \+ Prompt-as-Prefix (PaP) | Dự báo dài/ngắn hạn, few-shot, zero-shot |
| **AutoTimes** (NeurIPS 2024\)37 | Tự hồi quy đóng băng | Decoder-only LLM bất kỳ | Chỉ cập nhật \~0,1% tham số | Chiếu phân đoạn \+ nhúng nhãn thời gian văn bản \+ sinh tự hồi quy | Dự báo độ dài linh hoạt, in-context |
| **ChatTS** (PVLDB 2025\)7 | TS-MLLM bản địa | Qwen2.5-14B-Instruct | Huấn luyện 2 giai đoạn (Alignment \+ SFT) trên dữ liệu tổng hợp TSEvol | Patching \+ MLP 5 tầng \+ Ghép token đúng vị trí \+ Value-Preserved Norm | Hiểu biết đa biến, suy luận & hỏi đáp (TSQA) |
| **MM-TSFlib** (NeurIPS 2024\)4 | Hợp nhất đa phương thức | GPT-2-Small (đóng băng) \+ TSF backbone | Khóa LLM; chỉ huấn luyện lớp pooling/projection & TSF backbone | Luồng số song song luồng văn bản (Fact/Prediction) gắn nhãn thời gian nhị phân | Dự báo đa phương thức 9 lĩnh vực |

## **5\. Ưu điểm, hạn chế và Tiêu chí lựa chọn thực tiễn (When to Use)**

### **5.1. Ưu điểm cốt lõi**

Giá trị lớn nhất của LLMs for Time Series nằm ở **khả năng khai thác tín hiệu ngoại sinh phi cấu trúc**: khi chuỗi dữ liệu chịu tác động từ chính sách, thời tiết bất thường, sự cố kỹ thuật hay chiến dịch thương mại, việc tích hợp ngữ cảnh văn bản giúp hệ thống nắm bắt các bước ngoặt mà chuỗi lịch sử số chưa từng biểu hiện3. Kế đến là **khả năng tương tác và giải thích bằng ngôn ngữ tự nhiên**: các mô hình đa phương thức như ChatTS hay các hệ thống tăng cường tri thức như Insight Miner và TrafficGPT chuyển hóa biến động đa biến phức tạp thành lý giải nguyên nhân trực quan phục vụ ra quyết định7. Sau cùng, khung biểu diễn thống nhất giúp linh hoạt xử lý dữ liệu khuyết thiếu, độ dài chuỗi biến thiên và kết hợp nhiều yêu cầu phân tích trên cùng một nền tảng12.

### **5.2. Năm hạn chế kỹ thuật và rủi ro phương pháp luận**

Bên cạnh lợi ích, các nghiên cứu thực nghiệm giai đoạn 2023–2026 phơi bày năm hạn chế lớn cần đặc biệt thận trọng trước khi triển khai thực tế.  
Thứ nhất là **bẫy tách từ (Tokenization Pitfalls) trên dữ liệu số**. Nghiên cứu của Spathis và Kawsar (UbiComp 2023 / JAMIA 2024\) chỉ ra rằng các bộ tách từ BPE tiêu chuẩn thiếu tính nhất quán thập phân52. Các số nguyên liền kề bị cắt mảnh tùy tiện—ví dụ chuỗi 480, 481, 482 được mã hóa thành dãy token ID 22148, 11, 4764, 16, 11, 4764, 17, trong đó 480 chiếm 1 token nhưng 481 và 482 bị chẻ thành 2 token—còn số thực 3.14159 bị phân mảnh thành 4 khúc 3 \+ . \+ 14 \+ 159 (18, 13, 1415, 19707\)53. Sự phân mảnh bất quy tắc này buộc LLM phải ghi nhớ mẫu thay vì xử lý thuật toán, đồng thời chịu nhiễu bởi khoảng trắng thừa và thiên kiến tần suất các mốc năm thế kỷ 20 trong kho tiền huấn luyện53.  
Thứ hai là **chi phí tính toán khổng lồ so với lợi ích biên trong dự báo thuần số**. Ngay cả khi đóng băng trọng số, toàn bộ quá trình lan truyền thuận và ngược vẫn phải đi qua hàng trăm triệu đến hàng tỷ tham số, đẩy thời gian huấn luyện, bộ nhớ GPU và độ trễ suy luận tăng vọt hàng trăm đến hàng nghìn lần1. Đáng chú ý hơn, nghiên cứu cắt bỏ tại NeurIPS 2024 cho thấy trên dự báo thuần số, lõi LLM hầu như không mang lại cải thiện thực chất nào so với các lớp tuyến tính hay attention đơn giản1.  
Thứ ba là **độ nhạy nhiễu, yếu kém suy luận zero-shot và "Khoảng trống thực thi" (Execution Gap)**. Các nghiên cứu độc lập ghi nhận LLM dự báo zero-shot chịu ảnh hưởng nặng bởi nhiễu ngẫu nhiên36 và gặp khó khăn lớn khi suy luận căn nguyên (etiology) chuỗi thời gian nếu không có huấn luyện đa phương thức chuyên biệt11. Trên bài toán có ngữ cảnh văn bản, nghiên cứu chẩn đoán năm 2025 của nhóm phát triển *Context is Key* phát hiện hiện tượng **"Execution Gap"**: mô hình giải thích đúng bằng lời rằng sự kiện sẽ làm chuỗi biến đổi theo chiều nào, nhưng lại thất bại khi chuyển lập luận đó thành con số dự báo chính xác54. Trong kịch bản tác nhân tự tìm tài liệu (chuẩn *Dr-CiK*), ngay cả các agent truy xuất tiên tiến nhất cũng chỉ thu hồi được dưới 5% bằng chứng gốc và bị tài liệu nhiễu đánh lừa trong hơn 80% trường hợp54.  
Thứ tư là **giới hạn cửa sổ ngữ cảnh và độ phức tạp trên chuỗi đa biến dài**. Dữ liệu tần suất cao hoặc số chiều lớn nhanh chóng làm bùng nổ độ dài chuỗi token và chi phí chú ý bậc hai; trong khi kỹ thuật gom mảng (patching) kích thước lớn để tiết kiệm tính toán lại có nguy cơ làm mờ thông tin ngữ nghĩa cục bộ7.  
Thứ năm là **rò rỉ dữ liệu tiền huấn luyện và rò rỉ thời gian (Data Contamination & Leakage)**. Nhiều tập chuẩn kinh điển đã công khai quá lâu—như ETT kết thúc năm 2018 và Electricity kết thúc năm 2019—làm tăng mạnh nguy cơ các chuỗi này đã nằm trong tập tiền huấn luyện của LLM hiện đại55. Ở các bộ dữ liệu đa phương thức thu thập từ web, rủi ro càng phức tạp hơn với ba dạng rò rỉ: rò rỉ tiền huấn luyện (văn bản web cũ nằm sẵn trong trọng số), **rò rỉ thời gian (temporal leakage)** khi truy xuất nhầm báo cáo phát hành sau thời điểm dự báo, và **rò rỉ mô tả (description leakage)** khi văn bản tiết lộ thẳng xu hướng tương lai55. Ngoài ra, các chuỗi hoàn toàn khác nhau nhưng chồng lấp chung giai đoạn thời gian vẫn có thể gây **rò rỉ gián tiếp** qua các cú sốc ngoại sinh chung (như đại dịch COVID-19 hay thời tiết địa phương)56. Điều này buộc cộng đồng phải phát triển giao thức kiểm toán thích ứng như **TSFMAudit** (2026)57 và các tập đánh giá mới hoàn toàn sau mốc cắt dữ liệu28.

### **5.3. Ma trận quyết định thực tiễn (When to Use / When Not to Use)**

| Kịch bản ứng dụng thực tế | Có nên dùng Text LLM? | Lựa chọn kiến trúc khuyến nghị | Lý do kỹ thuật cốt lõi |
| :---- | :---- | :---- | :---- |
| **Dự báo thuần số, dữ liệu trong miền dồi dào và sạch** (phụ tải điện, lưu lượng ổn định) | **Không nên** | PatchTST, iTransformer, DLinear, XGBoost hoặc SARIMA | Sai số tương đương hoặc thấp hơn LLM, tốc độ nhanh hơn nhiều bậc, chi phí triển khai rất thấp1 |
| **Dự báo thuần số, ít dữ liệu / khởi đầu lạnh** (nhiều chuỗi mới, lịch sử ngắn) | **Không ưu tiên Text LLM** | TSFMs thuần số (Chronos-2, TimesFM 2.5/3.0, Moirai 2.0) | Tiền huấn luyện chuyên biệt cho số học, độ trễ thấp hơn nhiều và vượt Text LLM khi không có văn bản5 |
| **Dự báo chịu tác động mạnh từ sự kiện, tin tức, lịch vận hành** (bán lẻ khuyến mãi, năng lượng thời tiết, kinh tế vĩ mô) | **Nên dùng (Hệ thống lai)** | TSFM/DL dự báo nền \+ LLM tích hợp ngữ cảnh (kiểu MM-TSFlib / Context-Aided) | Kết hợp độ chính xác số học với năng lực hiểu văn bản; giảm 15%–40% MSE trên Time-MMD và 66,4% RCRPS trên CiK3 |
| **Chẩn đoán nguyên nhân, giải thích bất thường, hỏi đáp đa biến** (AIOps, giám sát y tế, trợ lý BI) | **Rất nên dùng** | TS-MLLM bản địa (ChatTS-14B) hoặc Agent kết hợp công cụ thống kê | Tác vụ ngoài khả năng mô hình thuần số; ChatTS vượt GPT-4o \+46,0% căn chỉnh và \+25,8% suy luận6 |
| **Chuỗi tài chính nhiễu cực cao** (lợi suất cổ phiếu ngày, tỷ giá hối đoái) | **Chỉ dùng trích xuất tín hiệu văn bản** | Không dùng LLM (hay TSFM) đoán giá thuần số; dùng LLM phân tích báo cáo, tin tức làm biến ngoại sinh cho mô hình định lượng | Tỷ giá và lợi suất ngày gần bước đi ngẫu nhiên; TSFM zero-shot cho kết quả âm trên lợi suất cổ phiếu ngày và không thắng Naive trên tỷ giá28 |

## **6\. Demo và So sánh hiệu năng thực nghiệm (Demo & Compare Performance)**

### **6.1. So sánh hiệu năng dự báo dài hạn thuần số (Unimodal Long-Term Forecasting)**

Bảng dưới đây đối chiếu sai số MSE và MAE trung bình trên bốn tập dữ liệu chuẩn (Weather, Electricity, Traffic, ILI) từ báo cáo thực nghiệm của *Time-LLM* (ICLR 2024\)21 và bổ sung trung bình trên tập *ETTh1* qua 4 chân trời 96, 192, 336, 720 từ bảng tổng hợp của *Tan et al.* (NeurIPS 2024\)2. Lưu ý minh bạch về giới hạn nguồn dữ liệu: bảng chỉ số SMAPE và MASE chi tiết theo từng tần suất trên tập dự báo ngắn hạn M4 không có sẵn đầy đủ trong các trích lục công bố được tổng hợp ở đây, do đó so sánh định lượng tập trung vào các tập dự báo dài hạn có đủ cặp số liệu đối chiếu21.

| Tập dữ liệu (Độ đo trung bình) | Time-LLM (Llama-7B) | GPT4TS / OneFitsAll (GPT-2) | PatchTST (DL Transformer) | DLinear (Mô hình tuyến tính) | TimesNet (DL 2D-CNN) | FEDformer (Transformer cũ) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| **Weather** (MSE / MAE)49 | **0.225** / **0.257** | 0.237 / 0.270 | **0.225** / 0.264 | 0.248 / 0.300 | 0.259 / 0.287 | 0.309 / 0.360 |
| **Electricity** (MSE / MAE)49 | **0.158** / **0.252** | 0.167 / 0.263 | 0.161 / **0.252** | 0.166 / 0.263 | 0.192 / 0.295 | 0.214 / 0.327 |
| **Traffic** (MSE / MAE)49 | **0.388** / 0.264 | 0.414 / 0.294 | 0.390 / **0.263** | 0.433 / 0.295 | 0.620 / 0.336 | 0.610 / 0.376 |
| **ILI** (MSE / MAE)49 | **1.435** / 0.801 | 1.925 / 0.903 | 1.443 / **0.797** | 2.169 / 1.041 | 2.139 / 0.931 | 2.847 / 1.144 |
| **ETTh1** (Avg MSE / MAE, H ∈ {96, 192, 336, 720})2\* | **0.408** / **0.423** | 0.428 / 0.426 | — | 0.423 / 0.437 | — | — |

\*Cách tính trung bình ETTh1 từ 4 chân trời trong2: Time-LLM MSE \= (0,362 \+ 0,398 \+ 0,430 \+ 0,442) / 4 \= 0,408 (khớp21); OneFitsAll MSE \= (0,376 \+ 0,416 \+ 0,442 \+ 0,477) / 4 \= 0,428; DLinear MSE \= (0,375 \+ 0,405 \+ 0,439 \+ 0,472) / 4 \= 0,423. Trong một bảng đối chứng độc lập khác60, PatchTST đạt MSE 0,375 / 0,414 / 0,431 / 0,449 (trung bình 0,417) trên ETTh1, còn bản chạy lại Time-LLM ghi nhận mức MSE cao hơn (0,399 / 0,433 / 0,469 / 0,473 — trung bình 0,444), cho thấy kết quả nhạy cảm với cấu hình thực nghiệm.  
![image34](../report/assets/fig_34.png)  
Khoảng cách hiệu năng ở đây cực kỳ hẹp: *Time-LLM* chỉ giảm trung bình 1,4% MSE so với *PatchTST* (0,225 so với 0,225 trên Weather; 0,158 so với 0,161 trên Electricity; 0,388 so với 0,390 trên Traffic; 1,435 so với 1,443 trên ILI)21, trong khi *GPT4TS* có sai số cao hơn *PatchTST* trên cả bốn tập49. Quá trình phản biện công khai tại ICLR 2024 cũng từng ghi nhận tranh luận về tính nhất quán của tiêu chí dừng sớm (early stopping) trong mã nguồn và đặt câu hỏi liệu prompt khai báo tĩnh ở mức toàn tập dữ liệu có thực sự giúp mô hình nắm bắt biến động cục bộ từng cửa sổ hay không49.

### **6.2. Phản biện thực nghiệm: Thí nghiệm gỡ bỏ lõi LLM (Tan et al., NeurIPS 2024\)**

Để kiểm chứng đóng góp thực sự của lõi LLM, Tan và cộng sự (NeurIPS 2024\) đã thực hiện chuỗi thí nghiệm cắt bỏ trên ba mô hình LLM phổ biến (**Time-LLM**, **CALF**, **OneFitsAll**) qua 13 bộ dữ liệu chuẩn, sử dụng chính siêu tham số và mã nguồn gốc1. Ba biến thể đối chứng gồm: **w/o LLM** (gỡ bỏ hoàn toàn khối LLM, nối thẳng token đầu vào sang lớp đầu ra), **LLM2Attn** (thay khối LLM bằng một tầng Multi-Head Attention khởi tạo ngẫu nhiên) và **LLM2Trsf** (thay khối LLM bằng một khối Transformer cơ bản)2.  
Kết quả thách thức trực diện giả thuyết chuyển giao tri thức ngôn ngữ sang dự báo thuần số1. Trên 13 tập dữ liệu × 2 thước đo (26 trường hợp), các biến thể cắt bỏ LLM **vượt qua** *Time-LLM* ở **26/26 trường hợp**, vượt *CALF* ở **22/26 trường hợp** và vượt *OneFitsAll* ở **19/26 trường hợp**1 (lưu ý: trong trích lục bài báo gốc, số liệu sai số từng biến thể cắt bỏ trên các tập như Weather hay Electricity được trình bày dưới dạng biểu đồ cột thay vì bảng số chi tiết2). Ba phép kiểm định bổ sung càng củng cố kết luận này: xáo trộn thứ tự chuỗi đầu vào (**Shuffling Test**) không làm suy giảm đáng kể hiệu năng; khởi tạo lại ngẫu nhiên toàn bộ trọng số LLM (**Re-initialization Test**, xóa bỏ tri thức tiền huấn luyện) không gây tác động rõ rệt lên độ chính xác; và ở thiết lập **10% Few-shot**, LLM không tạo lợi thế so với các biến thể đơn giản1. Một bộ mã hóa gọn nhẹ chỉ gồm chia mảng và chú ý (**PAttn**) đạt kết quả ngang ngửa các LLM hàng tỷ tham số (trên ETTh1 H=96: PAttn đạt MAE 0,387 / MSE 0,383 so với Time-LLM 0,392 / 0,362; trên ETTh2 H=336: PAttn đạt MSE 0,338, thấp hơn Time-LLM 0,368)2.  
Sự đánh đổi về chi phí tính toán thể hiện rõ rệt nhất qua Bảng 4 của nghiên cứu2: trên tập Weather (H=96), *Time-LLM* tiêu tốn **6.642 triệu tham số** và **3.003 phút** (\>50 giờ) huấn luyện, trong khi biến thể **w/o LLM** chỉ có **0,198 triệu tham số** (nhỏ hơn khoảng 33.545 lần) và hoàn tất trong **1,91 phút** (nhanh hơn khoảng 1.572 lần; trung bình cả ba biến thể cắt bỏ chỉ dùng 0,245 triệu tham số và 2,17 phút)1.

| Phương pháp & Biến thể (H=96) | ETTh1 — Tham số (Triệu) | ETTh1 — Thời gian huấn luyện (Phút) | Weather — Tham số (Triệu) | Weather — Thời gian huấn luyện (Phút) |
| :---- | :---- | :---- | :---- | :---- |
| **Time-LLM (w/ LLM — Llama)**2 | 6,652.000 | 181.00 | 6,642.000 | 3,003.00 |
| Time-LLM (w/o LLM)2 | **0.198** | **0.99** | **0.198** | **1.91** |
| Time-LLM (LLM2Attn)2 | 0.202 | 1.41 | 0.202 | 2.22 |
| Time-LLM (LLM2Trsf)2 | 0.336 | 0.84 | 0.336 | 2.38 |
| **OneFitsAll (w/ LLM — GPT-2)**2 | 85.000 | 7.36 | 86.000 | 152.00 |
| OneFitsAll (w/o LLM)2 | **3.000** | **0.27** | **4.000** | **16.00** |
| OneFitsAll (LLM2Attn)2 | 5.000 | 0.70 | 7.000 | 21.00 |
| OneFitsAll (LLM2Trsf)2 | 8.000 | 0.64 | 10.000 | 24.00 |
| **CALF (w/ LLM — GPT-2)**2 | 180.000 | 3.28 | 180.000 | 12.00 |
| CALF (w/o LLM)2 | **8.000** | **0.35** | **8.000** | 2.32 |
| CALF (LLM2Attn)2 | 10.000 | 0.37 | 10.000 | 2.14 |
| CALF (LLM2Trsf)2 | 13.000 | 0.40 | 13.000 | **1.89** |

**![image35](../report/assets/fig_35.png)**

### **6.3. Bước ngoặt Đa phương thức: Hiệu năng khi có ngữ cảnh văn bản**

Bức tranh hiệu năng đảo chiều hoàn toàn khi bài toán vượt khỏi giới hạn dự báo thuần số để tích hợp thông tin văn bản thiết yếu hoặc đòi hỏi suy luận đa biến, thể hiện nhất quán trên ba chuẩn học thuật lớn giai đoạn 2024–2025.  
Trên bộ chuẩn **Time-MMD (Liu et al., NeurIPS 2024\)** trải rộng 9 lĩnh vực thực tế (Nông nghiệp, Khí hậu, Kinh tế, Năng lượng, Môi trường, Y tế, An ninh, Phúc lợi xã hội và Giao thông), hơn 1.000 thí nghiệm bằng khung *MM-TSFlib* ghi nhận các phiên bản đa phương thức vượt phiên bản đơn phương thức tương ứng trong **95% trường hợp**, giảm sai số MSE trung bình **trên 15%–20%** và đạt mức giảm **tới 40%** tại các miền giàu văn bản liên quan (trong khi miền có mức độ bất định sự kiện đột biến cao như An ninh/trợ cấp thiên tai hưởng lợi ít hơn)3.  
Trên bộ chuẩn **Context is Key — CiK (Williams et al., ICML 2025\)** gồm 71 tác vụ dự báo xác suất thuộc 7 miền mà văn bản là điều kiện bắt buộc để dự báo chính xác, số liệu Bảng 1 của bài báo làm rõ ranh giới năng lực của LLM5. Khi **không có ngữ cảnh**, cả hai LLM lớn là Llama-3.1-405B-Inst (RCRPS trung bình **0,473 ± 0,005**, hạng 34,334) và GPT-4o (**0,441 ± 0,008**, hạng 31,505) đều **thua kém** mô hình nền tảng thuần số gọn nhẹ Chronos-Tiny (**0,328 ± 0,001**, hạng 27,495)5. Ngược lại, khi **bổ sung ngữ cảnh bằng Direct Prompt**, sai số RCRPS của Llama-3.1-405B-Inst giảm mạnh xuống **0,159 ± 0,008** (giảm 66,4% so với chính nó không ngữ cảnh, và thấp hơn 51,5% so với Chronos-Tiny), còn GPT-4o giảm xuống **0,274 ± 0,010** (giảm 37,9%)5. Tuy vậy, phân rã theo 5 nhóm loại ngữ cảnh cũng bộc lộ một dị thường quan trọng: ở nhóm **Thông tin nhân quả (Causal Information)**, trong khi Llama-3.1-405B-Inst cải thiện từ 0,587 xuống 0,398, thì GPT-4o lại bị **tăng sai số** từ 0,504 lên **0,858**, cho thấy suy luận nhân quả định lượng vẫn là điểm yếu khó giải quyết ngay cả trên các mô hình tiền tiêu5.  
Trên bài toán hiểu biết và hỏi đáp chuỗi thời gian đa biến, **ChatTS (Xie et al., PVLDB 2025\)** được đánh giá qua 6 tác vụ căn chỉnh (xu hướng, mùa vụ, nhiễu, dao động cục bộ, tương quan, phân cụm) và 4 tác vụ suy luận dùng dữ liệu thực tế; kết quả cho thấy mô hình TS-MLLM bản địa nền Qwen2.5-14B này vượt các MLLM thị giác (như GPT-4o đọc ảnh biểu đồ), LLM văn bản và LLM Agent tới **\+46,0% trên nhóm tác vụ căn chỉnh** và **\+25,8% trên nhóm tác vụ suy luận**6.  
![image36](../report/assets/fig_36.png)

### **6.4. Thiết kế kịch bản Demo thực nghiệm tái lập cho buổi Seminar 15 phút**

Để liên kết trực tiếp với **Chủ đề \#5 (Đánh giá mô hình dự báo đúng cách: Data Leakage và Backtesting)** trong chương trình môn học, bạn có thể xây dựng một demo thực nghiệm gọn nhẹ, minh bạch và hoàn toàn tái lập trên dữ liệu công khai theo quy trình sau.  
**Giao thức dữ liệu chống rò rỉ (Contamination-Free Backtesting):** Với kịch bản dự báo thuần số, áp dụng nguyên tắc mốc kiểm thử hoàn toàn sau ngày phát hành checkpoint (tương tự giao thức *Contamination-free hold-out* chọn mốc gốc sau năm 2025 trên dữ liệu công khai cập nhật liên tục như Open-Meteo, lưới điện hoặc lượt xem Wikipedia) và đánh giá bằng **Rolling/Expanding Window Backtesting**, tuyệt đối chuẩn hóa riêng trên từng cửa sổ huấn luyện28. Với kịch bản đa phương thức, chọn 2–3 tác vụ mẫu từ tập **Context is Key (CiK)** (như phụ tải điện tăng đột biến do thời tiết hoặc trạm ATM ngừng hoạt động theo lịch14) hoặc miền Năng lượng/Y tế trong **Time-MMD**4, áp dụng bộ lọc thời gian nghiêm ngặt để chỉ đưa vào các văn bản có ngày công bố trước mốc bắt đầu chân trời dự báo55.  
**Cấu hình bốn nhóm mô hình đối chứng và thước đo đánh giá:**

| Nhóm đối chứng | Mô hình / Checkpoint mã nguồn mở gợi ý | Vai trò trong Demo | Thước đo đánh giá song hành |
| :---- | :---- | :---- | :---- |
| **1\. Thống kê / DL nhẹ** | Seasonal Naive, ARIMA hoặc DLinear / PatchTST | Chuẩn cơ sở nhanh, kiểm soát hiệu năng tối thiểu | MAE, MSE, MASE; thời gian chạy (ms) |
| **2\. TSFM thuần số** | amazon/chronos-2 hoặc google/timesfm-2.5-200m-pytorch28 | Đại diện mạnh nhất của nhóm thuần số zero-shot | MAE/MSE, CRPS phân vị; độ trễ suy luận |
| **3\. Text LLM thuần số** | LLMTime (tách chữ số) hoặc Direct Prompt không ngữ cảnh5 | Minh họa hạn chế số học, lỗi tách token và độ trễ | MAE/MSE, CRPS; chi phí token/giây |
| **4\. Multimodal LLM** | Direct Prompt kèm ngữ cảnh (CiK/Time-MMD) và ChatTS-14B-GPTQ-Int4 qua vllm5 | Chứng minh đột phá khi có văn bản sự kiện và năng lực giải thích bất thường | **RCRPS** (vùng quan tâm sự kiện), chất lượng giải thích, VRAM tiêu thụ |

**Phân bổ thời lượng thuyết trình chuẩn 15 phút:**

> 1. *Phút 0–2:* Đặt vấn đề và phân tách ranh giới Text LLMs với TSFMs (\#6, \#8).  
> 2. *Phút 2–5:* Phân loại bốn nhóm phương pháp và cơ sở lý thuyết (*Tại sao LLM ra đời trong bài toán chuỗi thời gian?*).  
> 3. *Phút 5–9:* Trình bày kiến trúc và cơ chế hoạt động của bốn công trình cột mốc (*LLMTime, One Fits All, Time-LLM, ChatTS*).  
> 4. *Phút 9–11:* Tổng hợp ưu điểm, năm hạn chế cốt lõi (nhấn mạnh bẫy BPE Tokenization và Data Contamination) cùng Ma trận *When to Use*.  
> 5. *Phút 11–14:* Đối chiếu trực quan hai mảng thực nghiệm (Tan et al. 2024 so với CiK/Time-MMD) và chạy minh họa Demo có/không có ngữ cảnh.  
> 6. *Phút 14–15:* Thông điệp kết luận và mở phần câu hỏi thảo luận.

## **7\. Câu hỏi thảo luận cho buổi Seminar (Discussion Questions)**

> 1. **Nghịch lý Tan et al. (2024) và định hướng nghiên cứu tương lai:** Khi các biến thể gỡ bỏ hoàn toàn lõi Llama-7B khỏi Time-LLM vẫn vượt bản gốc trên 26/26 phép đo và huấn luyện nhanh hơn tới 1.572 lần1, liệu hướng "tái lập trình LLM văn bản cho dự báo thuần số" có còn giá trị ứng dụng, hay cộng đồng nên tách bạch hẳn thành TSFMs cho dự báo số và LLMs cho suy luận đa phương thức?  
> 2. **Thị trường tài chính nhiễu cao — Dự báo giá hay trích xuất tín hiệu tin tức?** Với các chuỗi gần bước đi ngẫu nhiên như lợi suất cổ phiếu ngày hoặc tỷ giá (nơi cả TSFM lẫn LLM thuần số đều không vượt được baseline ngây thơ28), vai trò tối ưu của LLM trong một hệ thống định lượng nên là trực tiếp sinh giá dự báo hay chuyển hóa tin tức và báo cáo thành biến ngoại sinh có cấu trúc cho mô hình thống kê?  
> 3. **Khắc phục "Khoảng trống thực thi" (Execution Gap) và suy luận nhân quả:** Khi một LLM giải thích đúng bằng lời về tác động sự kiện nhưng lại sai lệch con số dự báo—thậm chí bị tăng sai số RCRPS từ 0,504 lên 0,858 trên ngữ cảnh nhân quả như trường hợp GPT-4o ở chuẩn CiK5—những cơ chế kỹ thuật nào (như ràng buộc toán học, gọi công cụ tính toán hay phản tư lặp) là cần thiết để bảo đảm độ tin cậy khi vận hành thực tế?  
> 4. **Rò rỉ dữ liệu tiền huấn luyện và cuộc khủng hoảng đánh giá:** Khi các tập chuẩn phổ biến như ETT (kết thúc 2018\) hay Electricity (2019) đã công khai nhiều năm trước thời điểm tiền huấn luyện LLM55, làm sao thiết lập một chuẩn đánh giá công bằng để phân biệt năng lực tổng quát hóa thật sự với việc ghi nhớ dữ liệu cũ, đặc biệt khi có cả rò rỉ gián tiếp từ các cú sốc thời gian chung56?  
> 5. **Bài toán kinh tế (ROI) khi triển khai tại doanh nghiệp:** Trên chuẩn Context is Key, mô hình đứng đầu là Llama-3.1-405B-Inst đòi hỏi hạ tầng khổng lồ so với các mô hình chuyên biệt34. Trong bối cảnh ngân sách tính toán hạn chế, giải pháp nào khả thi nhất cho doanh nghiệp: sử dụng TS-MLLM lượng tử hóa 4-bit (như ChatTS-14B-GPTQ51), hay xây dựng hệ thống lai chỉ kích hoạt LLM nhẹ khi phát hiện sự kiện bất thường?

## **8\. Tài liệu tham khảo (References)**

### **A. Bài báo tổng quan, định vị và phân tích cơ chế nền tảng**

> 1. **Jin, M., Zhang, Y., Chen, W., Zhang, K., Liang, Y., Yang, B., Wang, J., Pan, S., & Wen, Q. (2024).** Position: What Can Large Language Models Tell Us about Time Series Analysis. *Proceedings of the 41st International Conference on Machine Learning (ICML 2024\)*. arXiv:2402.02713. DOI: 10.48550/arXiv.2402.0271312.  
> 2. **Zhang, X., Chowdhury, R. R., Gupta, R. K., & Shang, J. (2024).** Large Language Models for Time Series: A Survey. *Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI 2024\)*. arXiv:2402.01801. DOI: 10.48550/arXiv.2402.0180113.  
> 3. **Li, W., Xie, Z., Liang, Y., Hao, X., Cheng, Y., Pei, D., & Meng, X. (2025).** From Time Series Analysis to Question Answering: A Survey in the LLM Era. *arXiv preprint arXiv:2506.11512*18.  
> 4. **Spathis, D., & Kawsar, F. (2024).** The first step is the hardest: Pitfalls of Representing and Tokenizing Temporal Data for Large Language Models. *Journal of the American Medical Informatics Association (JAMIA)* (trình bày ban đầu tại GenAI4PC @ UbiComp 2023). arXiv:2309.06236. DOI: 10.48550/arXiv.2309.0623652.  
> 5. **Delétang, G., Ruoss, A., Duquenne, P.-A., Catt, E., Genewein, T., Mattern, C., Grau-Moya, J., Wenliang, L. K., Aitchison, M., Orseau, L., et al. (2023).** Language Modeling Is Compression. *arXiv preprint arXiv:2309.10668*27.

### **B. Các công trình phương pháp cốt lõi về LLMs cho Chuỗi thời gian**

> 6. **Gruver, N., Finzi, M., Qiu, S., & Wilson, A. G. (2023).** Large Language Models Are Zero-Shot Time Series Forecasters. *Advances in Neural Information Processing Systems (NeurIPS 2023\)*, 36\. arXiv:2310.0782027.  
> 7. **Zhou, T., Niu, P., Wang, X., Sun, L., & Jin, R. (2023).** One Fits All: Power General Time Series Analysis by Pretrained LM. *Advances in Neural Information Processing Systems (NeurIPS 2023 Spotlight)*. arXiv:2302.11939. DOI: 10.48550/arXiv.2302.1193946.  
> 8. **Jin, M., Wang, S., Ma, L., Chu, Z., Zhang, J. Y., Shi, X., Chen, P.-Y., Liang, Y., Li, Y.-F., Pan, S., & Wen, Q. (2024).** Time-LLM: Time Series Forecasting by Reprogramming Large Language Models. *The 12th International Conference on Learning Representations (ICLR 2024\)*. arXiv:2310.01728. DOI: 10.48550/arXiv.2310.0172821.  
> 9. **Xue, & Salim (2023).** PromptCast: A New Prompt-based Learning Paradigm for Time Series Forecasting. *IEEE Transactions on Knowledge and Data Engineering (TKDE)*12.  
> 10. **Cao, D., Jia, F., Arik, S. O., Pfister, T., Zheng, Y., Ye, W., & Liu, Y. (2024).** TEMPO: Prompt-based Generative Pre-trained Transformer for Time Series Forecasting. *The 12th International Conference on Learning Representations (ICLR 2024\)*. arXiv:2310.0494811.  
> 11. **Liu et al. (2024).** AutoTimes: Autoregressive Time Series Forecasters via Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS 2024\)*37.

### **C. Hệ thống Đa phương thức, Tác nhân suy luận và Bộ chuẩn đánh giá**

> 12. **Xie, Z., Li, Z., He, X., Xu, L., Wen, X., Zhang, T., Chen, J., Shi, R., & Pei, D. (2025).** ChatTS: Aligning Time Series with LLMs via Synthetic Data for Enhanced Understanding and Reasoning. *Proceedings of the VLDB Endowment (PVLDB)*, 18(8), 2385–2398. DOI: 10.14778/3742728.3742735 (arXiv:2412.03104)7.  
> 13. **Liu, H., Xu, S., Zhao, Z., Kong, L., Kamarthi, H., Sasanur, A. B., Sharma, M., Cui, J., Wen, Q., Zhang, C., & Prakash, B. A. (2024).** Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis. *Advances in Neural Information Processing Systems (NeurIPS 2024 — Datasets and Benchmarks Track)*. arXiv:2406.08627. DOI: 10.48550/arXiv.2406.086273.  
> 14. **Williams, A. R., Ashok, A., Marcotte, E., Zantedeschi, V., Subramanian, J., Riachi, R., Requeima, J., Lacoste, A., Rish, I., Chapados, N., & Drouin, A. (2025).** Context is Key: A Benchmark for Forecasting with Essential Textual Information. *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025\)*. arXiv:2410.18959. DOI: 10.48550/arXiv.2410.189595.  
> 15. **Wang et al. (tác giả liên hệ: Zhao, J., & Gu, J.) (2024).** From News to Forecast: Integrating Event Analysis in LLM-Based Time Series Forecasting with Reflection. *Advances in Neural Information Processing Systems (NeurIPS 2024\)*20.  
> 16. **Requeima, J., Bronskill, J., Choi, D., Turner, R. E., & Duvenaud, D. (2024).** LLM Processes: Numerical Predictive Distributions Conditioned on Natural Language. *arXiv preprint arXiv:2405.12856*34.

### **D. Nghiên cứu phản biện, Kiểm toán rò rỉ dữ liệu và Các mô hình đối chứng (DL & TSFMs)**

> 17. **Tan, M., Merrill, M. A., Gupta, V., Althoff, T., & Hartvigsen, T. (2024).** Are Language Models Actually Useful for Time Series Forecasting? *Advances in Neural Information Processing Systems (NeurIPS 2024\)*. arXiv:2406.16964. DOI: 10.48550/arXiv.2406.169642.  
> 18. **Merrill, M. A., Tan, M., Gupta, V., Hartvigsen, T., & Althoff, T. (2024).** Language Models Still Struggle to Zero-Shot Reason About Time Series. *arXiv preprint arXiv:2404.11757*11.  
> 19. **TSFMAudit (2026).** TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models. *arXiv preprint arXiv:2605.26161*57.  
> 20. **Aksu et al. (2024).** GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation. *arXiv preprint arXiv:2410.10393*28.  
> 21. **Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., Shen, H., Shchur, O., Rangapuram, S. S., Arango, S. P., Kapoor, S., et al. (2024).** Chronos: Learning the Language of Time Series. *arXiv preprint arXiv:2403.07815* (và phiên bản kế nhiệm **Chronos-2: From Univariate to Universal Forecasting**, 2025\)8.  
> 22. **Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).** TimesFM (A Decoder-Only Foundation Model for Time-Series Forecasting). *arXiv preprint arXiv:2310.10688*81.  
> 23. **Woo et al. (2024).** Moirai (Unified Training of Universal Time Series Forecasting Transformers). *arXiv preprint arXiv:2402.02592*83.  
> 24. **Nie et al. (2023).** A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST)19.  
> 25. **Zeng et al. (2023).** Are Transformers Effective for Time Series Forecasting? (DLinear)36.  
> 26. **Liu, Y., et al. (2024).** iTransformer: Inverted Transformers Are Effective for Time Series Forecasting9.

#### **Works cited**

> 1. Evaluating LLMs for Time Series Forecasting \| PDF \- Scribd, [https\://www\.scribd.com/document/838428946/Are-Language-Models-Actually-Useful-for-Time-Series](https://www.scribd.com/document/838428946/Are-Language-Models-Actually-Useful-for-Time-Series)  
> 2. Are Language Models Actually Useful for Time Series Forecasting?, [https\://proceedings.neurips.cc/paper\_files/paper/2024/file/6ed5bf446f59e2c6646d23058c86424b-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/6ed5bf446f59e2c6646d23058c86424b-Paper-Conference.pdf)  
> 3. Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis, [https\://arxiv.org/html/2406.08627v4](https://arxiv.org/html/2406.08627v4)  
> 4. Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis, [https\://proceedings.neurips.cc/paper\_files/paper/2024/file/8e7768122f3eeec6d77cd2b424b72413-Paper-Datasets\_and\_Benchmarks\_Track.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/8e7768122f3eeec6d77cd2b424b72413-Paper-Datasets_and_Benchmarks_Track.pdf)  
> 5. Context is Key: A Benchmark for Forecasting with Essential Textual, [https\://raw.githubusercontent.com/mlresearch/v267/main/assets/williams25a/williams25a.pdf](https://raw.githubusercontent.com/mlresearch/v267/main/assets/williams25a/williams25a.pdf)  
> 6. (PDF) ChatTS: Aligning Time Series with LLMs via Synthetic Data for, [https\://www\.researchgate.net/publication/386454722\_ChatTS\_Aligning\_Time\_Series\_with\_LLMs\_via\_Synthetic\_Data\_for\_Enhanced\_Understanding\_and\_Reasoning](https://www.researchgate.net/publication/386454722_ChatTS_Aligning_Time_Series_with_LLMs_via_Synthetic_Data_for_Enhanced_Understanding_and_Reasoning)  
> 7. ChatTS: Aligning Time Series with LLMs via Synthetic Data for, [https\://www\.vldb.org/pvldb/vol18/p2385-xie.pdf](https://www.vldb.org/pvldb/vol18/p2385-xie.pdf)  
> 8. Context is Key: A Benchmark for Forecasting with Essential Textual, [https\://www\.researchgate.net/publication/385216287\_Context\_is\_Key\_A\_Benchmark\_for\_Forecasting\_with\_Essential\_Textual\_Information](https://www.researchgate.net/publication/385216287_Context_is_Key_A_Benchmark_for_Forecasting_with_Essential_Textual_Information)  
> 9. Time Series Forecasting with Transformers: From Theory to, [https\://miraflow.ai/blog/time-series-forecasting-transformers-theory-to-implementation](https://miraflow.ai/blog/time-series-forecasting-transformers-theory-to-implementation)  
> 10. Forecasting Realized Volatility with Time Series Foundation Models, [https\://arxiv.org/html/2607.05291v1](https://arxiv.org/html/2607.05291v1)  
> 11. Language Models Still Struggle to Zero-shot Reason about Time, [https\://arxiv.org/html/2404.11757v1](https://arxiv.org/html/2404.11757v1)  
> 12. What Can Large Language Models Tell Us about Time Series Analysis, [https\://raw.githubusercontent.com/mlresearch/v235/main/assets/jin24i/jin24i.pdf](https://raw.githubusercontent.com/mlresearch/v235/main/assets/jin24i/jin24i.pdf)  
> 13. Large Language Models for Time Series: A Survey \- IJCAI, [https\://ijcai.org/proceedings/2024/0921.pdf](https://ijcai.org/proceedings/2024/0921.pdf)  
> 14. Context is Key: A Benchmark for Forecasting with Essential Textual, [https\://arxiv.org/html/2410.18959v1](https://arxiv.org/html/2410.18959v1)  
> 15. A Frequency-Aware Approach to Multimodal Time-Series Forecasting, [https\://arxiv.org/html/2602.01588v3](https://arxiv.org/html/2602.01588v3)  
> 16. LLM-PS: Empowering Large Language Models for Time Series, [https\://arxiv.org/pdf/2503.09656](https://arxiv.org/pdf/2503.09656)  
> 17. ChatTS: Aligning Time Series with LLMs via Synthetic Data ... \- arXiv, [https\://arxiv.org/html/2412.03104v3](https://arxiv.org/html/2412.03104v3)  
> 18. From Time Series Analysis to Question Answering: A Survey in the, [https\://arxiv.org/html/2506.11512v2](https://arxiv.org/html/2506.11512v2)  
> 19. REGULARIZED TIME-SERIES FORECASTING VIA DENOISED, [https\://openreview.net/pdf/c73ec02e25c23af95e8142e6808b6eb35a6f9334.pdf](https://openreview.net/pdf/c73ec02e25c23af95e8142e6808b6eb35a6f9334.pdf)  
> 20. Large Language models for Time Series Analysis \- arXiv, [https\://arxiv.org/html/2506.11040v1](https://arxiv.org/html/2506.11040v1)  
> 21. time-llm: time series forecasting \- ICLR Proceedings, [https\://proceedings.iclr.cc/paper\_files/paper/2024/file/680b2a8135b9c71278a09cafb605869e-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2024/file/680b2a8135b9c71278a09cafb605869e-Paper-Conference.pdf)  
> 22. What Can Large Language Models Tell Us about Time Series Analysis, [https\://arxiv.org/pdf/2402.02713](https://arxiv.org/pdf/2402.02713)  
> 23. Empowering Large Language Models for Time Series Forecasting, [https\://www\.computer.org/csdl/proceedings-article/icdm/2025/959900a733/2eowADKs2wo](https://www.computer.org/csdl/proceedings-article/icdm/2025/959900a733/2eowADKs2wo)  
> 24. From News to Forecast: Integrating Event Analysis in LLM-Based, [https\://proceedings.neurips.cc/paper\_files/paper/2024/file/6aef8bffb372096ee73d98da30119f89-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/6aef8bffb372096ee73d98da30119f89-Paper-Conference.pdf)  
> 25. Large Language Models for Time Series: A Survey \- arXiv, [https\://arxiv.org/html/2402.01801v1](https://arxiv.org/html/2402.01801v1)  
> 26. time-llm: time series forecasting by reprogramming large language, [https\://www\.researchgate.net/publication/377980313\_TIME-LLM\_TIME\_SERIES\_FORECASTING\_BY\_REPROGRAMMING\_LARGE\_LANGUAGE\_MODELS](https://www.researchgate.net/publication/377980313_TIME-LLM_TIME_SERIES_FORECASTING_BY_REPROGRAMMING_LARGE_LANGUAGE_MODELS)  
> 27. Large Language Models Are Zero-Shot Time Series Forecasters, [https\://openreview.net/pdf?id=md68e8iZK1](https://openreview.net/pdf?id=md68e8iZK1)  
> 28. Pretraining Familiarity Survives a Contamination-Free Hold-Out \- arXiv, [https\://arxiv.org/html/2609.10357v1](https://arxiv.org/html/2609.10357v1)  
> 29. Generative Pre-trained Transformers Are Large Time Series Models, [https\://ise.thss.tsinghua.edu.cn/\~mlong/doc/Timer-icml24.pdf](https://ise.thss.tsinghua.edu.cn/~mlong/doc/Timer-icml24.pdf)  
> 30. An Open Pretraining Recipe for Time Series Foundation Models, [https\://arxiv.org/html/2609.13956v2](https://arxiv.org/html/2609.13956v2)  
> 31. LLM-based Agents for Forecasting and Prediction \- arXiv, [https\://arxiv.org/pdf/2608.23058](https://arxiv.org/pdf/2608.23058)  
> 32. The Evolution of Financial Time Series Forecasting: From Classical, [https\://www\.preprints.org/manuscript/202506.2416](https://www.preprints.org/manuscript/202506.2416)  
> 33. Forecasting Realized Volatility with Time Series Foundation Models, [https\://arxiv.org/pdf/2607.05291](https://arxiv.org/pdf/2607.05291)  
> 34. Context is Key: A Benchmark for Forecasting with Essential Textual, [https\://www\.alphaxiv.org/abs/2410.18959](https://www.alphaxiv.org/abs/2410.18959)  
> 35. Zero-Shot Transfer of Foundation Time-Series Forecasters to, [https\://scholarworks.lsuneworleans.edu/cgi/viewcontent.cgi?article=4740\&context=td](https://scholarworks.lsuneworleans.edu/cgi/viewcontent.cgi?article=4740&context=td)  
> 36. Revisiting LLMs as Zero-Shot Time-Series Forecasters \- arXiv, [https\://arxiv.org/html/2506.00457v1](https://arxiv.org/html/2506.00457v1)  
> 37. Autoregressive Time Series Forecasters via Large Language Models, [https\://bytez.com/docs/neurips/95975/paper?\_c=eyJ2IjoxLCJyZWxhdGVkIjpbImNvZGUiLCJyZWZlcmVuY2VzIiwiY29uZmVyZW5jZSJdfQ%3D%3D](https://bytez.com/docs/neurips/95975/paper?_c=eyJ2IjoxLCJyZWxhdGVkIjpbImNvZGUiLCJyZWZlcmVuY2VzIiwiY29uZmVyZW5jZSJdfQ%3D%3D)  
> 38. Generalizing Time Series Representation with Large Language Model, [https\://arxiv.org/html/2405.02358v1](https://arxiv.org/html/2405.02358v1)  
> 39. qingsongedu/Awesome-TimeSeries-SpatioTemporal-LM-LLM: A, [https\://github.com/qingsongedu/Awesome-TimeSeries-SpatioTemporal-LM-LLM](https://github.com/qingsongedu/Awesome-TimeSeries-SpatioTemporal-LM-LLM)  
> 40. What Can Large Language Models Tell Us about Time Series Analysis, [https\://arxiv.org/html/2402.02713v2](https://arxiv.org/html/2402.02713v2)  
> 41. Personalized Adapter for Large Meteorology Model on Devices, [https\://openreview.net/forum?id=llTroju97T¬eId=zmfQbdUNqg](https://openreview.net/forum?id=llTroju97T&noteId=zmfQbdUNqg)  
> 42. Large Language Models Are Zero-Shot Time Series Forecasters, [https\://www\.alphaxiv.org/abs/2310.07820](https://www.alphaxiv.org/abs/2310.07820)  
> 43. GitHub \- ngruver/llmtime, [https\://github.com/ngruver/llmtime](https://github.com/ngruver/llmtime)  
> 44. [https\://arxiv.org/pdf/2310.07820](https://arxiv.org/pdf/2310.07820)  
> 45. Large Language Models for Time Series: A Survey \- ResearchGate, [https\://www\.researchgate.net/publication/382789104\_Large\_Language\_Models\_for\_Time\_Series\_A\_Survey](https://www.researchgate.net/publication/382789104_Large_Language_Models_for_Time_Series_A_Survey)  
> 46. References \- PyPOTS 2.1 documentation, [https\://docs.pypots.com/en/latest/references.html](https://docs.pypots.com/en/latest/references.html)  
> 47. Peisong Niu 牛培淞, [https\://psacfc.github.io/](https://psacfc.github.io/)  
> 48. GitHub \- KimMeen/Time-LLM: \[ICLR 2024\] Official implementation of, [https\://github.com/KimMeen/Time-LLM](https://github.com/KimMeen/Time-LLM)  
> 49. Time Series Forecasting by Reprogramming Large Language Models, [https\://openreview.net/forum?id=Unb5CVPtae](https://openreview.net/forum?id=Unb5CVPtae)  
> 50. Zhe Xie \- Tsinghua University, [https\://xiez22.github.io/](https://xiez22.github.io/)  
> 51. xiezhe24/ChatTS-14B-GPTQ-Int4 \- Hugging Face, [https\://huggingface.co/xiezhe24/ChatTS-14B-GPTQ-Int4](https://huggingface.co/xiezhe24/ChatTS-14B-GPTQ-Int4)  
> 52. The first step is the hardest: Pitfalls of Representing and Tokenizing, [https\://arxiv.org/abs/2309.06236](https://arxiv.org/abs/2309.06236)  
> 53. The first step is the hardest: pitfalls of representing and tokenizing, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC11339515/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339515/)  
> 54. Arjun Ashok, [https\://ashok-arjun.github.io/](https://ashok-arjun.github.io/)  
> 55. A High-Fidelity Multimodal Benchmark for Time Series Forecasting, [https\://arxiv.org/html/2509.24789v5](https://arxiv.org/html/2509.24789v5)  
> 56. Challenges and Requirements for Benchmarking Time Series, [https\://arxiv.org/html/2510.13654v2](https://arxiv.org/html/2510.13654v2)  
> 57. TSFMAudit: Data Contamination Auditing in Forecasting Time Series, [https\://arxiv.org/pdf/2605.26161](https://arxiv.org/pdf/2605.26161)  
> 58. (PDF) TSFMAudit: Data Contamination Auditing in Forecasting Time, [https\://www\.researchgate.net/publication/405318164\_TSFMAudit\_Data\_Contamination\_Auditing\_in\_Forecasting\_Time\_Series\_Foundation\_Models](https://www.researchgate.net/publication/405318164_TSFMAudit_Data_Contamination_Auditing_in_Forecasting_Time_Series_Foundation_Models)  
> 59. Rethinking Multimodal Time-Series Forecasting Evaluation \- arXiv, [https\://arxiv.org/html/2607.06973v1](https://arxiv.org/html/2607.06973v1)  
> 60. Multi-Patch Prediction: Adapting LLMs for Time Series ... \- arXiv, [https\://arxiv.org/html/2402.04852v2](https://arxiv.org/html/2402.04852v2)  
> 61. LLM用于时序预测真的不行，连推理能力都没用到原创 \- CSDN博客, [https\://blog.csdn.net/python12345678\_/article/details/140436798](https://blog.csdn.net/python12345678_/article/details/140436798)  
> 62. Ming Jin: Homepage, [https\://mingjin.dev/](https://mingjin.dev/)  
> 63. What Can Large Language Models Tell Us about Time Series Analysis, [https\://arxiv.org/abs/2402.02713](https://arxiv.org/abs/2402.02713)  
> 64. Large Language Models for Time Series: A Survey \- arXiv, [https\://arxiv.org/abs/2402.01801](https://arxiv.org/abs/2402.01801)  
> 65. ‪Zhe Xie‬ \- ‪Google Scholar‬, [https\://scholar.google.com.hk/citations?user=NbXMQfEAAAAJ\&hl=en](https://scholar.google.com.hk/citations?user=NbXMQfEAAAAJ&hl=en)  
> 66. Dimitris Spathis — AI Researcher, [https\://dispathis.com/](https://dispathis.com/)  
> 67. One Fits All:Power General Time Series Analysis by Pretrained LM, [https\://arxiv.org/html/2302.11939v6](https://arxiv.org/html/2302.11939v6)  
> 68. Activities \- ORCID, [https\://orcid.org/0000-0003-1789-5413](https://orcid.org/0000-0003-1789-5413)  
> 69. Time Series Forecasting by Reprogramming Large Language Models, [https\://arxiv.org/abs/2310.01728](https://arxiv.org/abs/2310.01728)  
> 70. Enhancing Zero-Shot Time Series Forecasting in Off-the-Shelf LLMs, [https\://aclanthology.org/2026.findings-acl.2054.pdf](https://aclanthology.org/2026.findings-acl.2054.pdf)  
> 71. Position: Empowering Time Series Reasoning with Multimodal LLMs, [https\://arxiv.org/html/2502.01477v1](https://arxiv.org/html/2502.01477v1)  
> 72. arXiv:2505.02583v1 \[cs.LG\] 5 May 2025, [https\://arxiv.org/pdf/2505.02583](https://arxiv.org/pdf/2505.02583)  
> 73. \[2412.03104\] ChatTS: Aligning Time Series with LLMs via Synthetic, [https\://arxiv.org/abs/2412.03104](https://arxiv.org/abs/2412.03104)  
> 74. Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis, [https\://arxiv.org/abs/2406.08627](https://arxiv.org/abs/2406.08627)  
> 75. Context is Key: A Benchmark for Forecasting with Essential Textual, [https\://arxiv.org/abs/2410.18959](https://arxiv.org/abs/2410.18959)  
> 76. Are Language Models Actually Useful for Time Series Forecasting?, [https\://www\.researchgate.net/publication/381704515\_Are\_Language\_Models\_Actually\_Useful\_for\_Time\_Series\_Forecasting](https://www.researchgate.net/publication/381704515_Are_Language_Models_Actually_Useful_for_Time_Series_Forecasting)  
> 77. TSFMAudit: Data Contamination Auditing in Forecasting Time Series, [https\://arxiv.org/html/2605.26161v1](https://arxiv.org/html/2605.26161v1)  
> 78. A High-Quality Open Time Series Forecasting Benchmark, [https\://www\.researchgate.net/publication/403262681\_QuitoBench\_A\_High-Quality\_Open\_Time\_Series\_Forecasting\_Benchmark](https://www.researchgate.net/publication/403262681_QuitoBench_A_High-Quality_Open_Time_Series_Forecasting_Benchmark)  
> 79. Towards a General Time Series Forecasting Model with Unified, [https\://bytez.com/docs/icml/46383/paper?\_c=eyJ2IjoxLCJyZWxhdGVkIjpbImNvZGUiLCJyZWZlcmVuY2VzIiwiY29uZmVyZW5jZSJdfQ%3D%3D](https://bytez.com/docs/icml/46383/paper?_c=eyJ2IjoxLCJyZWxhdGVkIjpbImNvZGUiLCJyZWZlcmVuY2VzIiwiY29uZmVyZW5jZSJdfQ%3D%3D)  
> 80. WhatIf-Bench: Benchmarking Intervention-Aware Time Series ... \- arXiv, [https\://arxiv.org/html/2610.26582v2](https://arxiv.org/html/2610.26582v2)  
> 81. 2408/2408.17253.md · huggingchat/papers-content \- Hugging Face, [https\://huggingface.co/buckets/huggingchat/papers-content/tree/2408/2408.17253.md](https://huggingface.co/buckets/huggingchat/papers-content/tree/2408/2408.17253.md)  
> 82. Foundation Model Forecasts: Form and Function \- arXiv, [https\://arxiv.org/html/2510.19345v1](https://arxiv.org/html/2510.19345v1)  
> 83. Foundation Model Forecasts: Form and Function \- arXiv, [https\://arxiv.org/pdf/2510.19345](https://arxiv.org/pdf/2510.19345)  
> 84. LeForecast: Enterprise Hybrid Forecast by Time Series Intelligence, [https\://www\.researchgate.net/publication/390354530\_LeForecast\_Enterprise\_Hybrid\_Forecast\_by\_Time\_Series\_Intelligence](https://www.researchgate.net/publication/390354530_LeForecast_Enterprise_Hybrid_Forecast_by_Time_Series_Intelligence)  
> 85. Rethinking Evaluation in the Era of Time Series Foundation Models, [https\://arxiv.org/html/2510.13654v3](https://arxiv.org/html/2510.13654v3)  
> 86. Time Series Forecasting by Reprogramming Large Language Models, [https\://www\.semanticscholar.org/paper/Time-LLM%3A-Time-Series-Forecasting-by-Reprogramming-Jin-Wang/16f01c1b3ddd0b2abd5ddfe4fdb3f74767607277](https://www.semanticscholar.org/paper/Time-LLM%3A-Time-Series-Forecasting-by-Reprogramming-Jin-Wang/16f01c1b3ddd0b2abd5ddfe4fdb3f74767607277)  
> 87. benchmarking deep learning architectures for hydrologic prediction, [https\://hess.copernicus.org/articles/29/6811/2025/](https://hess.copernicus.org/articles/29/6811/2025/)  
> 88. A Multi‐Scale Patching Channel‐Independent Transformer for, [https\://doras.dcu.ie/32912/1/MSPCIFormer\_ExpertSystems\_v3.pdf](https://doras.dcu.ie/32912/1/MSPCIFormer_ExpertSystems_v3.pdf)  
> 89. Hybrid Spatio-Temporal Deep Learning Models for Multi-Task, [https\://www\.mdpi.com/2073-431X/15/3/183](https://www.mdpi.com/2073-431X/15/3/183)
