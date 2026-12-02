# Xiangqi AI — Hệ thống AI chơi cờ tướng

Dự án môn học **Machine Learning nâng cao** (`ML-Advance-Group`) xây dựng môi trường cờ tướng, các AI agent, giao diện thi đấu trên web và quy trình tạo dữ liệu, huấn luyện, đánh giá thực nghiệm.

Mục tiêu của dự án là so sánh các phương pháp chọn nước đi: từ luật heuristic và tìm kiếm đối kháng đến Monte Carlo Tree Search (MCTS), học tăng cường dạng bảng và MCTS kết hợp mạng neural đã huấn luyện trước.

> Phạm vi README: thư mục `project/` trên nhánh `main`, tại commit [`9780cc4`](https://github.com/Ko4rut/ML-Advance-Group/tree/9780cc4124ab772af545b1b11bb73dfc1a505adc). Các thư mục bài lab ở repository không thuộc ứng dụng này.

## Mục lục

- [1. Chức năng hiện có](#1-chức-năng-hiện-có)
- [2. Kiến trúc hệ thống](#2-kiến-trúc-hệ-thống)
- [3. Các AI agent](#3-các-ai-agent)
- [4. Cài đặt và chạy website](#4-cài-đặt-và-chạy-website)
- [5. Sử dụng Arena và Replay](#5-sử-dụng-arena-và-replay)
- [6. Pipeline dữ liệu và huấn luyện](#6-pipeline-dữ-liệu-và-huấn-luyện)
- [7. Đánh giá thực nghiệm](#7-đánh-giá-thực-nghiệm)
- [8. API](#8-api)
- [9. Cấu trúc source code](#9-cấu-trúc-source-code)
- [10. Kiểm thử và xử lý lỗi](#10-kiểm-thử-và-xử-lý-lỗi)
- [11. Giới hạn và hướng phát triển](#11-giới-hạn-và-hướng-phát-triển)

## 1. Chức năng hiện có

| Thành phần | Trạng thái trong source |
|---|---|
| Xiangqi Engine | Luật di chuyển, nước đi hợp lệ, chiếu, kết thúc ván, reset và clone state |
| Arena | Người vs người, người vs AI, AI vs AI; gợi ý ô hợp lệ, chạy/dừng AI, reset, giao diện sáng/tối |
| Game Replay | Đọc JSON/JSONL tại trình duyệt, phát lại từng nước, điều chỉnh tốc độ và chọn ván |
| AI cổ điển | Random, Rule-Based, A*, Minimax, Alpha-Beta, MCTS |
| Tabular Q-Learning | Huấn luyện offline và suy luận từ checkpoint; cần cấu hình checkpoint để dùng qua API |
| Neural MCTS | PUCT kết hợp policy/value network pretrained; cần PyTorch CPU và checkpoint hợp lệ |
| Data pipeline | Sinh ván, ingest Bronze, chuẩn hóa Silver, tạo Gold theo tác vụ |
| Tournament | Đấu vòng tròn, ngân sách mặc định hoặc cùng thời gian, resume, báo cáo Elo và thống kê |
| DQN / AlphaZero | Skeleton; chưa có quy trình huấn luyện và agent hoàn chỉnh để chạy trên Arena |

**Công nghệ:** Python ≥ 3.10, FastAPI, Pydantic, Uvicorn, PyYAML; Next.js 16.4, React 19.3, TypeScript, Tailwind CSS 4. PyTorch là runtime tùy chọn cho Neural MCTS. Google Colab/Drive phục vụ các tác vụ dữ liệu và thực nghiệm offline; không bắt buộc để chơi web.

## 2. Kiến trúc hệ thống

### 2.1. Tổng quan

```mermaid
flowchart TB
    U[Người dùng] --> F
    subgraph WEB[Frontend - Next.js]
        F[Arena /] --> C[API client]
        R[Replay /replay] --> P[Parser và playback]
        P --> B[ChessBoard]
        F --> B
    end
    U --> R
    J[(File JSON hoặc JSONL)] --> P
    C <-->|REST JSON| API
    subgraph BE[Backend - FastAPI]
        API[Routes /api/v1] --> S[MatchService]
        S --> E[XiangqiEnv / GameEngine]
        S --> O[OpeningBookService]
        S --> A[Agent interface]
        A --> CL[Random / Rules / A* / Minimax / Alpha-Beta / MCTS]
        A --> Q[Tabular Q Agent]
        A --> N[Neural MCTS Agent]
        Q --> QT[(Q-table checkpoint)]
        N --> PV[PolicyValueAdapter / PyTorch CPU]
        PV --> W[(Pretrained weights)]
        CL --> E
        Q --> E
        N --> E
    end
    subgraph OFF[Offline - CLI / Colab]
        D[Batch / Data pipeline / Training] --> QT
        T[Tournament / Evaluation] --> L[(Game logs / Reports)]
    end
    D --> J
    L --> X[Replay exporter]
    X --> J
    T --> A
    D --> E
```

Backend là nguồn quyết định luật cờ cho Arena. Frontend hiển thị bàn cờ, gửi yêu cầu và cập nhật theo snapshot trả về từ API. Replay là tính năng riêng, chạy cục bộ trên trình duyệt và không cần API replay.

### 2.2. Luồng một lượt chơi

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant UI as Arena
    participant API as FastAPI
    participant MS as MatchService
    participant E as Xiangqi Engine
    participant A as AI Agent
    User->>UI: Tạo trận và chọn hai bên
    UI->>API: POST /matches
    API->>MS: Tạo environment và agent
    MS-->>UI: Snapshot ban đầu
    alt Lượt người chơi
        UI->>API: GET /matches/id/legal-moves
        API->>MS: Lấy nước hợp lệ
        MS->>E: Sinh legal moves
        E-->>UI: Danh sách nước hợp lệ (qua API)
        User->>UI: Chọn nước đi
        UI->>API: POST /matches/id/moves
        API->>MS: Kiểm tra expected_ply và nước đi
    else Lượt AI
        UI->>API: POST /matches/id/step
        API->>MS: Kiểm tra expected_ply
        MS->>A: Chọn nước nếu không dùng opening book
        A-->>MS: Nước đi đề xuất
    end
    MS->>E: Kiểm tra và áp dụng nước đi
    E-->>MS: State mới và kết quả
    MS-->>UI: Snapshot mới (qua API)
    UI-->>User: Cập nhật bàn cờ
```

Mỗi trận có một `XiangqiEnv`. `MatchService` lưu trận trong bộ nhớ tiến trình, vì vậy restart backend sẽ mất các trận đang chơi. Chạy một API worker để tránh các tiến trình có kho trận khác nhau. `expected_ply` giúp từ chối yêu cầu dựa trên snapshot cũ.

### 2.3. Biểu diễn bàn cờ và luật

- Bàn cờ 10 hàng × 9 cột, biểu diễn bằng 90 số nguyên theo row-major (`index = row * 9 + col`). Hàng 0 là phía đen; đỏ đi trước.
- Quân đỏ mang mã dương, quân đen mã âm, ô trống là 0. Trị tuyệt đối: 1 Tướng, 2 Sĩ, 3 Tượng, 4 Mã, 5 Xe, 6 Pháo, 7 Tốt.
- `GameState` bất biến; nước đi gồm `source`, `target` trong khoảng 0–89; một *ply* là một lượt của một bên.
- Engine lọc các nước khiến tướng bên đi bị chiếu; không có nước hợp lệ thì thua. Bộ luật đơn giản hóa mặc định xử lý lặp ba lần và 120 ply không ăn quân; chưa áp dụng đầy đủ luật trường chiếu/trường tróc của giải đấu.

## 3. Các AI agent

| Agent | API ID | Phương pháp | Điều kiện sử dụng |
|---|---|---|---|
| Random | `random` | Chọn ngẫu nhiên trong các nước hợp lệ | Có sẵn |
| Rule-Based | `rules` | Luật và điểm đánh giá thế cờ | Có sẵn |
| A* | `astar` | Tìm kiếm A* trên mô hình phản hồi đối thủ, có giới hạn và fallback | Có sẵn |
| Minimax | `minimax` | Tìm kiếm đối kháng max/min | Có sẵn |
| Alpha-Beta | `alphabeta` | Minimax với cắt tỉa alpha-beta | Có sẵn |
| MCTS | `mcts` | UCT, rollout ngắn, đánh giá tĩnh | Có sẵn |
| Tabular Q | `tabular_q` | Tra Q-table theo board và lượt đi, chọn hành động hợp lệ | Checkpoint đã cấu hình |
| Neural MCTS | `neural` | PUCT với policy/value từ pretrained network | PyTorch CPU + checkpoint xác minh |
| DQN | `dqn` | Dự kiến dùng mạng Q | Chưa triển khai, API không cho chọn |

A* hiện dùng `h(n)=0` và chi phí số ply; giả định đối thủ đáp theo một mô hình tham lam. Đây không phải thuật toán bảo đảm chiến thắng trước mọi phản hồi của đối thủ.

Tabular Q dùng Q-table sparse, khóa trạng thái chính xác; khi không có hành động hợp lệ được hỗ trợ, API dùng Rule-Based làm fallback. Nó không phải DQN.

Neural MCTS sử dụng checkpoint pretrained từ [cc-lite](https://github.com/hskl18/cc-lite) (Apache-2.0), không phải mô hình AlphaZero do nhóm tự huấn luyện. Hai lựa chọn là `distill-v4-large` (mặc định) và `distill-v4`.

```mermaid
flowchart LR
    S[GameState] --> E[Legal moves + encoding]
    E --> N[Policy / Value network]
    N --> P[Prior của nước đi + value]
    P --> M[PUCT search]
    M --> V[Visit counts]
    V --> A[Nước đi hợp lệ]
    M -->|Mở rộng state| E
```

Cấu hình MCTS cổ điển tại [`configs/mcts.yaml`](project/backend/configs/mcts.yaml): UCT `c=1.4`, rollout capture-first, rollout depth 2, mục tiêu 1 giây/nước. Neural MCTS tại [`configs/neural_mcts.yaml`](project/backend/configs/neural_mcts.yaml): `c_puct=1.5`, mục tiêu mềm 3 giây/nước, CPU. Giới hạn thời gian mềm có thể bị vượt do chuẩn bị root và simulation đang thực hiện.

## 4. Cài đặt và chạy website

### 4.1. Yêu cầu

- Git, Python ≥ 3.10 (chọn phiên bản có wheel PyTorch phù hợp nếu bật Neural MCTS).
- Node.js 20.9+ (khuyến nghị Node.js LTS tương thích với Next.js 16) và npm.
- Hai terminal riêng để chạy backend và frontend.

```bash
git clone https://github.com/Ko4rut/ML-Advance-Group.git
cd ML-Advance-Group
```

### 4.2. Backend — terminal 1

Từ repository root, tạo môi trường ảo nếu chưa có:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd project/backend
python -m pip install -e ".[api,test]"
Copy-Item .env.example .env
```

Hoặc Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
cd project/backend
python -m pip install -e ".[api,test]"
cp .env.example .env
```

Nếu đã có `.env`, giữ cấu hình riêng thay vì ghi đè. Sau đó chạy từ `project/backend`:

```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

| Địa chỉ | Công dụng |
|---|---|
| http://localhost:8000/docs | Swagger UI / thử API |
| http://localhost:8000/api/v1/health | Kiểm tra API sống |
| http://localhost:8000/api/v1/agents | Danh sách agent và trạng thái `available` |
| http://localhost:8000/api/v1/models/tabular-q/status | Trạng thái và kích thước Q-table |

### 4.3. Bật Tabular Q-Learning

Trong `project/backend/.env`:

```dotenv
XIANGQI_TABULAR_Q_CHECKPOINT=models/tabular_q/q_table.json.gz
```

Checkpoint có sẵn trong cây source tại commit được kiểm tra. Đường dẫn tương đối được tính từ `project/backend`. Nếu dùng checkpoint riêng trên Drive, xem [TABULAR_Q_API.md](project/backend/TABULAR_Q_API.md) để cài extra `drive`, thiết lập Google ADC và file ID; không đặt cả hai nguồn nếu muốn dùng Drive.

### 4.4. Bật Neural MCTS (tùy chọn)

Dừng backend đang chạy. Trong cùng virtualenv và thư mục `project/backend`:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0"
python scripts/fetch_neural_checkpoint.py --model distill-v4-large
```

Nếu PyTorch CPU index không hỗ trợ hệ điều hành/phiên bản Python đang dùng, tham khảo [hướng dẫn model](project/backend/models/neural/README.md) và chọn runtime tương thích; có thể dùng `python -m pip install -e ".[neural]"` cho bản PyTorch mặc định của nền tảng.

Mặc dù hai file `.pt` đã xuất hiện trong Git tree tại commit này, cần đảm bảo chúng tồn tại đầy đủ và khớp manifest tại máy chạy. Script cấp phát/kiểm tra checkpoint dùng nguồn đã ghim; backend không tự tải weights khi khởi động. Các cấu hình chính:

```dotenv
XIANGQI_NEURAL_ENABLED=true
XIANGQI_NEURAL_MODEL=distill-v4-large
XIANGQI_NEURAL_DEVICE=cpu
```

Khởi động lại API. Mở `/api/v1/agents`, kiểm tra `neural.available` (phần tử có `id: "neural"`). Nếu `false`, đọc `unavailable_reason`. Đổi sang `distill-v4` cần checkpoint tương ứng. Để chỉ chạy agent cổ điển, có thể đặt `XIANGQI_NEURAL_ENABLED=false` rồi restart.

### 4.5. Frontend — terminal 2

Từ repository root:

```bash
cd project/frontend
npm ci
npm run dev
```

Mở **http://localhost:3000**. Frontend mặc định gọi `http://localhost:8000/api/v1`.

Nếu chạy backend ở địa chỉ khác, tạo `project/frontend/.env.local`:

```dotenv
NEXT_PUBLIC_XIANGQI_API_URL=http://localhost:8000/api/v1
```

Sửa `XIANGQI_CORS_ORIGINS` trong backend `.env` nếu origin của web thay đổi, sau đó restart hai ứng dụng. Mặc định backend cho phép `localhost:3000` và `127.0.0.1:3000`.

Để build và chạy frontend production cục bộ:

```bash
npm run build
npm run start
```

## 5. Sử dụng Arena và Replay

### 5.1. Arena (`/`)

1. Chọn loại người chơi hoặc agent cho hai bên.
2. Nhấn **Tạo trận đấu**. Đỏ đi trước.
3. Nếu tới lượt người, chọn quân và ô đích được đánh dấu. AI sẽ phản hồi tự động sau nước người chơi khi phù hợp.
4. Nếu AI đi trước hoặc cả hai phía là AI, nhấn **Chạy AI** để bắt đầu. Có thể dừng và reset trận.

Opening book có thể được dùng cho trận AI cổ điển; các trận có Tabular Q hoặc Neural MCTS mặc định không dùng book để agent trực tiếp chọn nước từ đầu, trừ khi cấu hình rõ.

### 5.2. Replay (`/replay`)

Mở http://localhost:3000/replay hoặc chọn Replay trong menu. Upload file JSON/JSONL, chọn ván nếu file chứa nhiều ván, sau đó dùng nút đầu/cuối, lùi/tiến, play/pause, thanh tua và tốc độ. Không cần backend để phát lại file có sẵn.

Ví dụ file `demo.json` (khi không có `initial_board`, dùng thế khai cuộc chuẩn):

```json
{
  "game_id": "demo",
  "initial_side": "red",
  "moves": [
    {"ply": 1, "action": {"source": 54, "target": 45}},
    {"ply": 2, "action": {"source": 27, "target": 36}}
  ]
}
```

Hỗ trợ Alpha-Beta raw/Silver, tọa độ dạng `b2e2` (`moves[].move`), JSON array, object có `games`, hoặc JSONL. Giới hạn: 30 MB, 1.000 ván/file, 1.000 ply/ván. Parser kiểm tra hình dạng, tọa độ, lượt, sở hữu quân và nhất quán board nếu có; không thay thế engine kiểm tra toàn bộ luật cờ. Snapshot đơn lẻ từ Arena không đủ lịch sử để replay.

**Dùng ván thật đã có sẵn** (upload trực tiếp):

- [Neural MCTS đỏ vs MCTS đen](project/backend/docs/neural_mcts/evidence/phase4/game-large-neural-red-vs-classic.json)
- [MCTS đỏ vs Neural MCTS đen](project/backend/docs/neural_mcts/evidence/phase4/game-large-neural-black-vs-classic.json)

**Tự sinh ván mới** từ `project/backend`:

```bash
python -m src batch --red alphabeta --black rules --games 1 --red-depth 2 --black-depth 2 --max-plies 40 --opening-mode none --output replay-demo.jsonl --quiet
```

Upload `project/backend/replay-demo.jsonl`. Đổi tên output nếu chạy lại. CLI `batch` hiện chỉ hỗ trợ `random`, `rules`, `minimax`, `alphabeta`, `astar`. Với MCTS/Tabular Q/Neural MCTS, sử dụng tournament hoặc log thực nghiệm phù hợp.

**Trích một ván từ giải đấu đã lưu:**

```bash
python -m scripts.export_tournament_replay --input results/tournaments/20261112-091526_501370b5/games.jsonl --red alphabeta --black mcts --output replay-tournament.json
```

Chi tiết: [REPLAY.md](project/frontend/REPLAY.md).

## 6. Pipeline dữ liệu và huấn luyện

Kiến trúc Medallion tách dữ liệu gốc, dữ liệu đã kiểm tra và dữ liệu đầu vào theo tác vụ ML. Pipeline chạy offline, độc lập với website.

```mermaid
flowchart TD
    A[Alpha-Beta self-play JSONL] --> B
    C[CCPD PGN] --> B
    B[01 Bronze: raw + SHA-256 manifest] --> S[02 Silver: parse / replay / validate / deduplicate]
    S --> G[03 Gold: split theo game / reward]
    G --> P[Policy imitation train / val / test]
    G --> Q[Offline RL train / val / test]
    Q --> T[Offline Tabular Q-Learning]
    T --> M[(q_table.json.gz + report.json)]
    M --> I[Tabular Q inference / Arena / Tournament]
    P --> H[Dataset sẵn cho policy learning; trainer hoàn chỉnh chưa có]
    W[(Pretrained cc-lite checkpoint)] --> N[Neural MCTS inference]
```

| Tầng | Công việc |
|---|---|
| Bronze | Sao chép nguyên bản file nguồn, lưu metadata và checksum; không sửa dữ liệu |
| Silver | Giải mã JSONL/PGN, replay bằng engine, kiểm tra, chuẩn hóa, loại trùng; xuất `games.jsonl`, `transitions.jsonl` |
| Gold | Gộp các Silver run hợp lệ, kiểm tra lại action và successor, tách train/val/test theo game, gán reward; xuất các split policy và offline RL |
| Training | Q-learning offline chỉ cập nhật Q từ train split, lưu checkpoint và report; val/test phục vụ đánh giá |

### 6.1. Chạy trên Google Colab

Mở các notebook trong [`project/backend/notebooks/`](project/backend/notebooks/) theo thứ tự:

| Bước | Notebook |
|---|---|
| 1. Tạo ván tự đấu | `xiangqi_colab_dataset_generator.ipynb` |
| 2. Ingest Bronze | `xiangqi_colab_bronze_ingestion.ipynb` |
| 3. Build Silver | `xiangqi_colab_data_pipeline.ipynb` |
| 4. Build Gold | `xiangqi_colab_gold_pipeline.ipynb` |
| 5. Train Tabular Q | `xiangqi_colab_tabular_qlearning.ipynb` |
| 6. Đánh giá agent (độc lập với training) | `xiangqi_colab_tournament.ipynb` |

Dữ liệu đầu vào được chuẩn bị trước trên Drive (thư mục `MyDrive/XiangqiAI/` theo hướng dẫn notebook). Chọn đúng nguồn, run ID, seed và thư mục đầu ra; nên chạy sample trước khi full. Notebook điều phối, còn logic chính nằm trong backend.

### 6.2. Chạy pipeline bằng CLI

Từ `project/backend`, sau khi cài backend. Ví dụ các đường dẫn minh họa dưới đây cần được thay bằng dữ liệu thực; thư mục output run mới không nên tồn tại trước đó.

```bash
# Bronze: sao chép dataset Alpha-Beta có sẵn
python -m scripts.ingest_bronze /path/to/datasets --destination-root /path/to/01_bronze --source alphabeta --source-version colab-batch-v1 --include '*.jsonl'

# Silver: Alpha-Beta và CCPD đã được ingest riêng
python -m scripts.build_silver /path/to/01_bronze/alphabeta/games.jsonl --output-dir /path/to/silver_ab
python -m scripts.build_ccpd_silver /path/to/01_bronze/ccpd --output-dir /path/to/silver_ccpd

# Gold: chọn các run đầy đủ, không gộp bản sample với full
python -m scripts.build_gold --silver-dirs /path/to/silver_ab /path/to/silver_ccpd --output-dir /path/to/gold_run --seed 42 --train-ratio 0.8 --val-ratio 0.1 --reward-mode shaped --gamma 0.99 --shaping-weight 0.15

# Train offline Q-learning
python -m scripts.train_tabular_qlearning --gold-dir /path/to/gold_run --output-dir /path/to/q_run --alpha 0.2 --gamma 0.99 --epochs 12 --seed 42
```

Với CCPD, cần có nguồn PGN được phép sử dụng và ingest Bronze với `--source ccpd` trước khi build Silver. Gold không sửa dữ liệu Silver. Để phục vụ web bằng model mới, đặt `XIANGQI_TABULAR_Q_CHECKPOINT` tới `/path/to/q_run/q_table.json.gz` rồi restart API.

Tham khảo [Bronze](project/backend/BRONZE_INGEST.md), [Silver](project/backend/UNIFIED_SILVER_PIPELINE.md), [Gold](project/backend/GOLD_PIPELINE.md), [Tabular Q-Learning](project/backend/TABULAR_QLEARNING.md).

## 7. Đánh giá thực nghiệm

### 7.1. CLI và tournament

Từ `project/backend`:

```bash
python -m src show
python -m src random --seed 42 --max-plies 20
python -m src tournament --help

# Chạy thử nhỏ trước
python -m src tournament --config configs/tournament_default.yaml --smoke --workers 1

# Hai chế độ đánh giá đầy đủ
python -m src tournament --config configs/tournament_default.yaml --workers 5
python -m src tournament --config configs/tournament_equal_time.yaml --workers 5
```

Cài thêm `matplotlib` nếu cần xuất biểu đồ PNG và máy chưa có thư viện này. Số worker nên phù hợp CPU/RAM, đặc biệt khi dùng neural model. Nếu checkpoint không có và agent được đặt `required: false`, tournament loại agent đó và ghi cảnh báo; đặt `required: true` trong config khi thực nghiệm yêu cầu đủ agent.

- `default`: mỗi agent dùng tham số mặc định tương ứng API.
- `equal_time`: các agent tìm kiếm có cùng mục tiêu thời gian/nước (mặc định 1 giây); Random, Rule-Based và Tabular Q không bị ép chờ.
- Thiết kế hiện tại: 8 agent, 28 cặp, 50 khai cuộc khác nhau × 2 màu, 100 ván/cặp, tổng 2.800 ván **nếu đủ agent**. Ván chạm giới hạn 300 ply là truncated, không đồng nhất với hòa.

```mermaid
flowchart LR
    C[YAML config + opening book] --> T[Tournament runner]
    A[Agent registry + checkpoints] --> T
    T --> G[(games.jsonl)]
    T --> M[(manifest / progress)]
    G --> R[Evaluation report]
    M --> R
    R --> S[Standings / Elo + CI / crosstable / cost]
    G --> E[Replay exporter]
```

Có thể resume hoặc tạo lại report từ log, dùng đúng đường dẫn run:

```bash
python -m src tournament --resume /path/to/run --workers 2
python -m src tournament-report /path/to/run --no-plots
python -m src tournament-compare /path/to/default_run /path/to/equal_time_run
```

Kết quả mặc định lưu tại `project/backend/results/tournaments/<run-id>/`, gồm `games.jsonl`, `manifest.json`, `progress.json`, `run.log`, `summary/report.md`, các CSV và biểu đồ nếu có.

### 7.2. Kết quả đã lưu trong repository

Run [`20261112-091526_501370b5`](project/backend/results/tournaments/20261112-091526_501370b5/summary/report.md) ghi nhận 750/750 ván với 6 agent, 146 ván hòa, 2 truncated, không có ván lỗi. Điểm tính thắng = 1, hòa = 0.5, truncated = 0.5 theo bảng chính của report.

| Agent | % điểm | Elo tương đối |
|---|---:|---:|
| Alpha-Beta | 98.20% | 1018 |
| MCTS | 70.20% | 586 |
| A* (`heuristic`) | 53.80% | 427 |
| Tabular Q | 35.60% | 270 |
| Rule-Based | 33.40% | 251 |
| Random | 8.80% | 0 |

Đây là kết quả lịch sử của **6 agent với thiết kế cũ (50 ván/cặp)**, không phải kết quả của cấu hình 8 agent hiện tại. Elo lấy Random làm mốc 0, không phải Elo của người chơi thực tế. Chưa thể suy ra thứ hạng của Neural MCTS và Minimax trong giải đấu mới chỉ từ bảng này. Repository có các log kiểm chứng Neural MCTS riêng tại [evidence](project/backend/docs/neural_mcts/evidence/).

Chi tiết: [TOURNAMENT.md](project/backend/TOURNAMENT.md).

## 8. API

Base URL mặc định: `http://localhost:8000/api/v1`.

| Method | Endpoint | Mục đích |
|---|---|---|
| GET | `/health` | API health check |
| GET | `/agents` | Agent catalog và trạng thái khả dụng |
| GET | `/openings` | Danh sách khai cuộc |
| POST | `/matches` | Tạo trận |
| GET | `/matches/{match_id}` | Lấy snapshot |
| GET | `/matches/{match_id}/legal-moves?source=54` | Nước hợp lệ (lọc quân tùy chọn) |
| POST | `/matches/{match_id}/moves` | Nước của người chơi |
| POST | `/matches/{match_id}/step` | Yêu cầu AI thực hiện một lượt |
| POST | `/matches/{match_id}/reset` | Reset trận |
| GET | `/models/tabular-q/status` | Trạng thái Q-table |

Ví dụ kiểm tra nhanh bằng PowerShell:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/health
Invoke-RestMethod http://localhost:8000/api/v1/agents
```

API xử lý xung đột lượt/snapshot cũ bằng HTTP 409, nước không hợp lệ bằng 422, trận không tồn tại bằng 404 và agent không khả dụng bằng 503. Dùng Swagger UI để kiểm tra request/response schema đầy đủ; xem [API.md](project/backend/API.md).

## 9. Cấu trúc source code

```text
ML-Advance-Group/
├── README.md
└── project/
    ├── backend/
    │   ├── pyproject.toml
    │   ├── .env.example
    │   ├── configs/            # Cấu hình agent và tournament
    │   ├── models/             # Q-table, neural manifest và weights
    │   ├── notebooks/          # Colab runners
    │   ├── scripts/            # Pipeline, training, fetch model, replay export
    │   ├── results/            # Game logs và báo cáo thực nghiệm
    │   ├── experiments/        # Thử nghiệm Neural MCTS
    │   ├── docs/               # Thiết kế và bằng chứng kiểm thử
    │   ├── tests/
    │   └── src/
    │       ├── api/            # routes, models, services
    │       ├── environment/    # engine, state, luật, move generation
    │       ├── agents/         # Agent interface và thuật toán
    │       ├── search/         # Minimax, Alpha-Beta, MCTS, Neural search
    │       ├── encoding/       # Mã hóa observation và action
    │       ├── networks/       # Pretrained adapter và network skeleton
    │       ├── training/       # Batch, opening book, Q-learning
    │       ├── data/
    │       │   ├── 01_bronze/
    │       │   ├── 02_silver/
    │       │   └── 03_gold/
    │       ├── evaluation/     # Tournament, metrics, report
    │       ├── storage/        # Game records, checkpoints
    │       └── visualization/  # Render bàn cờ và công cụ phụ trợ
    ├── frontend/
    │   ├── package.json
    │   ├── public/assets/      # Hình quân cờ
    │   ├── tests/              # Playwright E2E
    │   └── src/
    │       ├── app/            # Trang Arena, /replay, CSS
    │       └── features/
    │           ├── arena/      # API, components, hooks, board helpers
    │           └── replay/     # Parser, hook, ReplayViewer
    └── docs/
```

## 10. Kiểm thử và xử lý lỗi

### Backend

Từ `project/backend` trong virtualenv đã cài extra `api,test`:

```bash
python -m unittest discover -s tests -v
python -m unittest tests.api.test_matches -v
python -m unittest tests.api.test_mcts_api -v
python -m unittest tests.test_export_tournament_replay -v
```

Một số test neural real checkpoint yêu cầu runtime và weights; nếu thiếu có thể bị skip. Để yêu cầu real checkpoint theo tài liệu model (PowerShell):

```powershell
$env:XIANGQI_NEURAL_REQUIRE_REAL = "1"
python -m unittest tests.networks.test_real_checkpoint -v
```

### Frontend

Từ `project/frontend`, cài dependencies, sau đó:

```bash
npm run lint
npm run build
npx playwright install chromium
```

Giữ dev server đang chạy (và backend cho test cần API), mở terminal khác tại `project/frontend`:

```bash
npm run test:e2e
npx playwright test tests/replay.spec.ts
```

Các log phase 5 đã lưu ghi nhận backend chạy 431 test (23 skipped) và 5 E2E neural test đều pass tại thời điểm thực nghiệm. Đây là bằng chứng lịch sử, không phải kết quả test mới của commit được đọc.

| Vấn đề | Cách kiểm tra |
|---|---|
| Frontend không kết nối backend | Kiểm tra `/health`, port 8000, biến API URL và CORS |
| Tabular Q `available=false` | Kiểm tra `.env`, file checkpoint và endpoint status; restart API |
| Neural MCTS không chọn được | Kiểm tra PyTorch trong đúng venv, checkpoint/manifest, `unavailable_reason`; restart API |
| Import `src` hoặc không tìm được `pyproject.toml` | Chạy từ `project/backend`, không phải `project/` |
| Replay không đọc file | Kiểm tra JSON/JSONL, có danh sách nước đi, kích thước và tọa độ hợp lệ |
| Tournament thiếu agent | Kiểm tra cảnh báo và `excluded_agents` trong manifest; provision checkpoint trước khi chạy |
| Không resume được tournament/batch | Dùng cùng run/output và cấu hình phù hợp; không đổi config tùy tiện |

## 11. Giới hạn và hướng phát triển

- DQN agent, DQN trainer và AlphaZero trainer hiện là skeleton; chưa công bố chúng là tính năng hoàn chỉnh.
- Neural MCTS dùng pretrained model bên ngoài; không có bằng chứng một pipeline tự huấn luyện AlphaZero end-to-end của nhóm đang chạy.
- Tabular Q chỉ bao phủ trạng thái đã học và phụ thuộc fallback khi gặp thế mới. Cần đánh giá coverage cùng kết quả đấu.
- API lưu trận trong RAM, chưa phải dịch vụ lưu trận lâu dài/multi-worker; Replay không tự lưu lịch sử Arena qua API.
- Bộ luật kết thúc giản lược và parser replay không kiểm tra toàn bộ luật giải đấu.
- Hướng mở rộng: hoàn thiện training policy/value hoặc DQN, lưu game history có thể export trực tiếp từ Arena, đánh giá đủ 8 agent theo hai budget mode và tối ưu search.

---

Tài liệu kỹ thuật chi tiết: [Backend](project/backend/README.md) · [Frontend integration](project/frontend/INTEGRATION.md) · [Neural model](project/backend/models/neural/README.md) · [Replay](project/frontend/REPLAY.md) · [Tournament](project/backend/TOURNAMENT.md).
