生成gguf文件
```
ls -lh ~/.ollama/models/blobs/
cp ~/.ollama/models/blobs/sha256-2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730 ~/qwen7b.gguf
```
启动llama-server
```
/Users/eliza16/Downloads/llama-b8929/llama-server \
  -m /Users/eliza16/qwen15.gguf \
  -c 4096
  ```
启动环境
```
source /Users/eliza16/repositories/futures/venv/bin/activate
bash scripts/build_news_features.sh
```

