import os
import re
import html

BASE_DIR = "/root/mpi_wordcount_experiment"

RAW_PATH = os.path.join(BASE_DIR, "data/optional_real/raw/enwik9")
CLEAN_PATH = os.path.join(BASE_DIR, "data/optional_real/processed/enwik9_clean.txt")
SIZED_DIR = os.path.join(BASE_DIR, "data/optional_real/sized")

TARGETS = {
    "small.txt": 5 * 1024 * 1024,
    "medium.txt": 50 * 1024 * 1024,
    "large.txt": 200 * 1024 * 1024,
}

LANG_PREFIXES = {
    "ar", "ast", "bg", "bs", "ca", "cs", "cy", "da", "de", "el", "eo", "es", "et",
    "eu", "fa", "fi", "fr", "ga", "gl", "he", "hr", "hu", "id", "io", "is", "it",
    "ja", "ka", "ko", "la", "lt", "lv", "mk", "ms", "nl", "nn", "no", "pl", "pt",
    "ro", "ru", "simple", "sk", "sl", "sq", "sr", "sv", "th", "tr", "uk", "vi",
    "zh", "zh-min-nan"
}

def is_language_link(line: str) -> bool:
    s = line.strip()
    if ":" not in s:
        return False
    prefix = s.split(":", 1)[0].lower()
    return prefix in LANG_PREFIXES

def clean_line(line: str) -> str:
    line = html.unescape(line)
    line = line.strip()

    # 删除重定向行
    if re.match(r"(?i)^#\s*redirect\b", line):
        return ""

    # 删除语言链接行，例如 zh:xxx, fr:xxx
    if is_language_link(line):
        return ""

    # 删除明显的 Wiki 表格和模板结构行
    if line.startswith(("{|", "|}", "|-", "!", "|")):
        return ""

    # 删除整行模板、图片、分类
    if re.match(r"^\s*\{\{.*\}\}\s*$", line):
        return ""
    if re.match(r"(?i)^\s*\[\[(file|image|category):", line):
        return ""

    # 删除 ref 标签及其中内容
    line = re.sub(r"(?is)<ref[^>]*>.*?</ref>", " ", line)
    line = re.sub(r"(?i)<ref[^>]*/>", " ", line)

    # 删除 XML / HTML 标签
    line = re.sub(r"<[^>]+>", " ", line)

    # 删除 URL
    line = re.sub(r"https?://\S+", " ", line)

    # 删除残留模板 {{...}}，多轮处理简单嵌套
    for _ in range(3):
        line = re.sub(r"\{\{[^{}]*\}\}", " ", line)

    # 删除 File/Image/Category 链接
    line = re.sub(r"(?i)\[\[(file|image|category):[^\]]+\]\]", " ", line)

    # 处理外部链接：[http://xxx label] -> label
    line = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", line)
    line = re.sub(r"\[https?://[^\]]+\]", " ", line)

    # 处理内部链接：[[A|B]] -> B
    line = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", line)

    # 处理内部链接：[[A]] -> A
    line = re.sub(r"\[\[([^\]]+)\]\]", r"\1", line)

    # 标题：== History == -> History
    line = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", line)

    # 删除残留 Wiki 符号
    line = line.replace("'''", "")
    line = line.replace("''", "")
    line = line.replace("[[", " ")
    line = line.replace("]]", " ")
    line = line.replace("{{", " ")
    line = line.replace("}}", " ")

    # 压缩空白
    line = re.sub(r"[ \t]+", " ", line).strip()

    # 删除太短或没有英文字母的行
    if len(line) < 3:
        return ""
    if not re.search(r"[A-Za-z]", line):
        return ""

    return line

def extract_and_clean():
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

    inside_text = False
    raw_lines = 0
    clean_lines = 0

    with open(RAW_PATH, "r", encoding="utf-8", errors="ignore") as fin, \
         open(CLEAN_PATH, "w", encoding="utf-8") as fout:

        for line in fin:
            raw_lines += 1
            line = line.rstrip("\n")

            if "<text" in line:
                inside_text = True
                line = re.sub(r"^.*?<text[^>]*>", "", line)

            if not inside_text:
                continue

            if "</text>" in line:
                line = re.sub(r"</text>.*$", "", line)
                end_text = True
            else:
                end_text = False

            cleaned = clean_line(line)

            if cleaned:
                fout.write(cleaned + "\n")
                clean_lines += 1

            if end_text:
                inside_text = False

            if raw_lines % 1000000 == 0:
                print(f"Processed raw lines: {raw_lines}, clean lines: {clean_lines}")

    print("Clean finished.")
    print("Raw lines:", raw_lines)
    print("Clean lines:", clean_lines)
    print("Clean file:", CLEAN_PATH)
    print("Clean size:", os.path.getsize(CLEAN_PATH), "bytes")

def make_sized_files():
    os.makedirs(SIZED_DIR, exist_ok=True)

    clean_size = os.path.getsize(CLEAN_PATH)
    largest_target = max(TARGETS.values())

    if clean_size < largest_target:
        raise RuntimeError(f"Clean file too small: {clean_size}, required: {largest_target}")

    for name, target in TARGETS.items():
        out_path = os.path.join(SIZED_DIR, name)
        written = 0

        with open(CLEAN_PATH, "r", encoding="utf-8", errors="ignore") as fin, \
             open(out_path, "w", encoding="utf-8") as fout:

            for line in fin:
                fout.write(line)
                written += len(line.encode("utf-8"))

                # 到达目标大小后，在完整行结束处停止
                if written >= target:
                    break

        print(f"{name}: {os.path.getsize(out_path)} bytes")

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(RAW_PATH)

    extract_and_clean()
    make_sized_files()

if __name__ == "__main__":
    main()
