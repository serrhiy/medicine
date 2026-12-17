# Atlas

## macOS

```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.13 git
git clone <URL_РЕПОЗИТОРИЯ> atlas
cd atlas
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 torchvision==0.29.2
pip install -e '.[dev]'
mkdir -p data/raw
cp ~/Downloads/macro.pdf ~/Downloads/micro.pdf ~/Downloads/preparates_list.pdf ~/Downloads/med-workshop.zip data/raw/
python tools/fetch_web_refs.py
python -m atlas.ingest
atlas
```

## Linux

```bash
sudo apt install python3-venv git
git clone <URL_РЕПОЗИТОРИЯ> atlas
cd atlas
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,x11]'
pip install --no-deps pynput==1.8.2
mkdir -p data/raw
cp ~/Downloads/macro.pdf ~/Downloads/micro.pdf ~/Downloads/preparates_list.pdf ~/Downloads/med-workshop.zip data/raw/
python tools/fetch_web_refs.py
python -m atlas.ingest
tools/gnome_shortcuts.sh
atlas
```
