import os
import re
import html

BASE_DIR = "/root/mpi_wordcount_experiment"

RAW_PATH = os.path.join(BASE_DIR, "data/optional_real/raw/enwik9")
CLEAN_PATH = os.path.join(BASE_DIR, "data/optional_real/processed/enwik9_prose.txt")
SIZED_DIR = os.path.join(BASE_DIR, "data/optional_real/sized_prose")

TARGETS = {
    "small.txt": 5 * 1024 * 1024,
    "medium.txt": 50 * 1024 * 1024,
    "large.txt": 200 * 1024 * 1024,
}

TAIL_HEADINGS = {
    "see also",
    "references",
    "reference",
    "external links",
    "external link",
    "notes",
    "footnotes",
    "bibliography",
    "further reading",
    "sources",
    "source",
    "project gutenberg etexts",
}

LANG_PREFIXES = {
    "aa","ab","af","als","am","an","ang","ar","arc","ast","az",
    "ba","be","bg","bh","bn","bo","br","bs",
    "ca","ce","ceb","co","cs","cy",
    "da","de","dv",
    "el","eo","es","et","eu",
    "fa","fi","fr","fy",
    "ga","gd","gl","gn","gu",
    "he","hi","hr","ht","hu","hy",
    "ia","id","io","is","it",
    "ja","jbo","ka","kk","km","kn","ko","ku","kw",
    "la","lb","li","ln","lo","lt","lv",
    "mg","mk","ml","mn","mo","mr","ms","mt",
    "nah","nds","ne","nl","nn","no",
    "oc","or","os",
    "pa","pl","pt",
    "ro","ru",
    "sa","scn","sco","sh","simple","sk","sl","sq","sr","sv",
    "ta","te","th","tl","tr","tt",
    "uk","ur",
    "vi","vo",
    "yi","yo",
    "zh","zh-min-nan"
}

NOISE_KEYWORDS = [
    "infobox",
    "taxobox",
    "geobox",
    "navbox",
    "succession box",
    "citenews",
    "citenewsauthor",
    "cite web",
    "cite book",
    "cite journal",
    "official website",
]

def normalize_heading(line: str) -> str:
    s = html.unescape(line).strip()
    s = re.sub(r"^[:*#;\s]+", "", s)
    s = re.sub(r"^=+\s*", "", s)
    s = re.sub(r"\s*=+$", "", s)
    return s.strip().lower()

def is_language_link(line: str) -> bool:
    s = line.strip()
    m = re.match(r"^([A-Za-z][A-Za-z0-9_-]{1,20}):", s)
    if not m:
        return False
    prefix = m.group(1).lower()
    return prefix in LANG_PREFIXES

def remove_templates(text: str) -> str:
    result = []
    i = 0
    depth = 0
    n = len(text)

    while i < n:
        if i + 1 < n and text[i:i+2] == "{{":
            depth += 1
            i += 2
            continue
        if i + 1 < n and text[i:i+2] == "}}" and depth > 0:
            depth -= 1
            i += 2
            continue
        if depth == 0:
            result.append(text[i])
        i += 1

    return "".join(result)

def remove_tables(text: str) -> str:
    lines = text.splitlines()
    output = []
    in_table = False

    for line in lines:
        s = line.strip()

        if s.startswith("{|"):
            in_table = True
            continue

        if in_table:
            if "|}" in s:
                in_table = False
            continue

        output.append(line)

    return "\n".join(output)

def clean_wiki_markup(text: str) -> str:
    text = html.unescape(text)

    # 删除注释
    text = re.sub(r"(?s)<!--.*?-->", " ", text)

    # 删除 ref 内容
    text = re.sub(r"(?is)<ref[^>]*>.*?</ref>", " ", text)
    text = re.sub(r"(?i)<ref[^>]*/>", " ", text)

    # 删除表格和模板
    text = remove_tables(text)
    text = remove_templates(text)

    # 删除 File / Image / Category 链接
    text = re.sub(r"(?i)\[\[(file|image|category):[^\]]+\]\]", " ", text)

    # 外部链接：[http://xxx label] -> label
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://[^\]]+\]", " ", text)

    # 内部链接：[[A|B]] -> B
    text = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", text)

    # 内部链接：[[A]] -> A
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)

    # 删除 HTML/XML 标签
    text = re.sub(r"<[^>]+>", " ", text)

    # 删除 URL
    text = re.sub(r"https?://\S+", " ", text)

    return text

def keep_as_prose(line: str) -> str:
    s = html.unescape(line).strip()

    if not s:
        return ""

    # 到这里还残留的重定向，直接丢弃
    if re.match(r"(?i)^#\s*redirect\b", s):
        return ""

    # 丢弃语言链接行
    if is_language_link(s):
        return ""

    # 丢弃列表、缩进、表格、定义行
    if s.startswith(("*", "#", ":", ";", "|", "!", "{", "}")):
        return ""

    low = s.lower()

    # 丢弃明显模板残留
    if any(k in low for k in NOISE_KEYWORDS):
        return ""

    # 丢弃常见说明性行
    if re.match(r"(?i)^(main article|see also|for other uses|this article|stub)\b", s):
        return ""

    # 标题形式去掉等号
    s = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", s).strip()

    # 清掉残留 Wiki 符号
    s = s.replace("[[", " ").replace("]]", " ")
    s = s.replace("{{", " ").replace("}}", " ")
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"[ \t]+", " ", s).strip()

    if not s:
        return ""

    # 删除过短行：标题、列表残留、孤立词会被过滤
    words = re.findall(r"[A-Za-z]+", s)
    if len(words) < 8:
        return ""

    # 至少要有足够英文字符
    ascii_letters = sum(1 for ch in s if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if ascii_letters < 40:
        return ""

    # 非 ASCII 字符太多，通常是外语链接或非英文段落
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    if non_ascii > len(s) * 0.25:
        return ""

    # 参数行、模板行残留
    if s.count("|") >= 2 or s.count("=") >= 3:
        return ""

    return s

def process_page(page_text: str):
    m = re.search(r"<text[^>]*>(.*?)</text>", page_text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return []

    text = m.group(1)
    text = html.unescape(text)

    # 整篇重定向页不要
    if re.match(r"(?is)^\s*#\s*redirect\b", text):
        return []

    text = clean_wiki_markup(text)

    output = []
    for line in text.splitlines():
        heading = normalize_heading(line)

        # 遇到尾部章节，整篇后面都不要
        if heading in TAIL_HEADINGS:
            break

        cleaned = keep_as_prose(line)
        if cleaned:
            output.append(cleaned)

    return output

def extract_prose():
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

    page_buffer = []
    in_page = False
    pages = 0
    written = 0

    with open(RAW_PATH, "r", encoding="utf-8", errors="ignore") as fin, \
         open(CLEAN_PATH, "w", encoding="utf-8") as fout:

        for line in fin:
            if "<page>" in line:
                in_page = True
                page_buffer = [line]
                continue

            if in_page:
                page_buffer.append(line)

                if "</page>" in line:
                    pages += 1
                    page_text = "".join(page_buffer)
                    paragraphs = process_page(page_text)

                    for p in paragraphs:
                        fout.write(p + "\n")
                        written += 1

                    in_page = False
                    page_buffer = []

                    if pages % 10000 == 0:
                        print(f"pages={pages}, prose_lines={written}")

    print("Prose extraction finished.")
    print("Pages:", pages)
    print("Prose lines:", written)
    print("Clean file:", CLEAN_PATH)
    print("Clean size:", os.path.getsize(CLEAN_PATH), "bytes")

def make_sized_files():
    os.makedirs(SIZED_DIR, exist_ok=True)

    clean_size = os.path.getsize(CLEAN_PATH)
    largest = max(TARGETS.values())

    if clean_size < largest:
        raise RuntimeError(
            f"Clean prose file too small: {clean_size} bytes, required {largest} bytes. "
            "Lower the filtering strength if needed."
        )

    for name, target in TARGETS.items():
        out_path = os.path.join(SIZED_DIR, name)
        written = 0

        with open(CLEAN_PATH, "r", encoding="utf-8", errors="ignore") as fin, \
             open(out_path, "w", encoding="utf-8") as fout:

            for line in fin:
                fout.write(line)
                written += len(line.encode("utf-8"))

                if written >= target:
                    break

        print(f"{name}: {os.path.getsize(out_path)} bytes")

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(RAW_PATH)

    extract_prose()
    make_sized_files()
    print("Prose dataset finished.")

if __name__ == "__main__":
    main()
