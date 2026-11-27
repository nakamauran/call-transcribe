"""通話文字起こし — exe 版の起動ファイル（GUI）.

PyInstaller のエントリポイント。`python -m call_transcribe.gui` と同じ
GUI を開く。exe 化するときは call-transcribe.spec がこのファイルを使う。
"""
from call_transcribe.gui import main

if __name__ == "__main__":
    main()
