# FunWestDoll Local Tagging PoC

本项目只读扫描 `\\Wr_nas\品牌部图片\【FunWestDoll】`，每个图包抽取 5-10 张图片，生成图包级标签建议，并把结果写到 `\\Wr_nas\新人培训\airo\FWtag`。

## 快速运行

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers pillow pandas tqdm pyyaml imagehash
python fwtag_scan.py --backend clip --max-packages 10
```

如果模型下载或依赖还没准备好，可以先验证扫描和输出：

```powershell
python fwtag_scan.py --backend heuristic --max-packages 10
```

全量扫描当前约 2164 个含图片文件夹，CPU 模式会花一段时间：

```powershell
python fwtag_scan.py --backend clip --min-samples 5 --max-samples 10
```

脚本默认会给文件夹名匹配到的业务词加权，例如“硅胶”“瑕疵品”“推广素材”。如果只想看纯模型分数：

```powershell
python fwtag_scan.py --backend clip --path-bonus 0
```

## 输出

- `fwtag_results_latest.csv`
- `fwtag_results_latest.json`
- 带时间戳的历史结果文件

脚本不会写入、删除、移动 `FunWestDoll` 输入目录中的任何文件。

## 内容元素标签

`fwtag_scan.py` 是固定业务分类标签；如果要识别图片内容元素，比如发色、眼睛、肤色、衣服、场景、道具，用：

```powershell
python fwtag_content_scan.py --max-packages 5 --min-samples 5 --max-samples 10
```

输出：

- `fwtag_content_results_latest.csv`
- `fwtag_content_results_latest.json`

候选元素标签在 `config/content_tags.yaml`，后续可以继续增加品牌需要的标签词。
