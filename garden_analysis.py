import re
import string
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.probability import FreqDist
from nltk.corpus import stopwords
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt

# Завантаження словника стоп-слів NLTK
try:
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
except Exception:
    pass

# Ключові слова тематики «Садівництво» для визначення теми тексту
GARDEN_KEYWORDS = {
    "сад", "садівництво", "дерево", "дерева", "яблуня", "груша", "слива",
    "вишня", "черешня", "малина", "смородина", "полуниця", "ґрунт", "земля",
    "компост", "перегній", "добриво", "полив", "обрізка", "крона", "пагони",
    "бруньки", "квіти", "троянди", "клумба", "врожай", "шкідники", "хвороби"
}

CUSTOM_STOPWORDS = {
    "і", "та", "або", "у", "в", "на", "з", "із", "до", "від", "по", "за",
    "для", "що", "як", "це", "не", "ж", "ще", "вже", "так", "там", "тут",
    "він", "вона", "воно", "вони", "ми", "ви", "я", "їх", "бути", "був",
    "була", "було", "є", "можна", "треба", "також"
}


# 1. Зчитування тексту з файлу з обробкою винятків
def read_text_from_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
        if not text.strip():
            print("Попередження: файл порожній.")
            return None
        return text
    except FileNotFoundError:
        print(f"Помилка: файл '{file_path}' не знайдено.")
        return None
    except OSError as e:
        print(f"Помилка доступу до файлу: {e}")
        return None


# 2. Попереднє оброблення, очищення тексту та аналіз частоти слів
def analyze_garden_text(text, min_len=3):
    if not text:
        return None, None

    # Очищення від цифр та пунктуації (регулярні вирази та string.punctuation з лекції)
    sentences = sent_tokenize(text.lower())
    
    tokens = []
    for sent in sentences:
        cleaned_sent = re.sub(r"\d+", " ", sent)
        cleaned_sent = re.sub(
            "[" + re.escape(string.punctuation) + "«»—–…]", " ", cleaned_sent
        )
        tokens.extend(word_tokenize(cleaned_sent))

    stop_words = set(CUSTOM_STOPWORDS)
    for lang in ("ukrainian", "english"):
        try:
            stop_words.update(stopwords.words(lang))
        except Exception:
            pass

    filtered_tokens = [
        w for w in tokens
        if w.isalpha() and len(w) >= min_len and w not in stop_words
    ]

    if not filtered_tokens:
        print("Помилка: після очищення не залишилось слів для аналізу.")
        return None, None

    freq_dist = FreqDist(filtered_tokens)

    # Визначення тематики на основі збігів зі словником садівництва
    garden_hits = sum(freq_dist[word] for word in GARDEN_KEYWORDS if freq_dist[word] > 0)
    share = (garden_hits / len(filtered_tokens)) * 100

    if garden_hits >= 3 and share >= 5.0:
        topic = "Садівництво"
    elif garden_hits > 0:
        topic = "Змішана тематика (є ознаки садівництва)"
    else:
        topic = "Інша тематика (ознак садівництва не виявлено)"

    info = {
        "topic": topic,
        "sentences": len(sentences),
        "total_words": len(filtered_tokens),
        "unique_words": len(freq_dist),
        "garden_hits": garden_hits,
        "share": round(share, 1),
    }
    return freq_dist, info


# 3. Побудова та збереження хмари слів
def build_wordcloud(freq_dist, output_img="garden_wordcloud.png", bg_color="white"):
    if not freq_dist:
        return

    all_stopwords = set(STOPWORDS).union(CUSTOM_STOPWORDS)
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\DejaVuSans.ttf",
    ]
    font_path = None
    for path in font_candidates:
        try:
            with open(path, "rb"):
                font_path = path
                break
        except OSError:
            continue

    wc = WordCloud(
        width=800,
        height=450,
        background_color=bg_color,
        stopwords=all_stopwords,
        font_path=font_path,
    ).generate_from_frequencies(freq_dist)

    wc.to_file(output_img)
    plt.figure(figsize=(8, 4.5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Хмара слів: Садівництво")
    plt.tight_layout()
    plt.show()


# 4. Збереження результатів аналізу у текстовий файл
def save_results_to_txt(info, top_words, output_txt="garden_result.txt"):
    try:
        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(f"Визначена тематика: {info['topic']}\n")
            f.write(f"Кількість речень: {info['sentences']}\n")
            f.write(f"Слів після очищення: {info['total_words']} (унікальних: {info['unique_words']})\n")
            f.write(f"Збігів за темою «Садівництво»: {info['garden_hits']} ({info['share']}%)\n\n")
            f.write("Топ слів за частотою:\n")
            for word, count in top_words:
                f.write(f"  {word}: {count}\n")
        print(f"Результати збережено у файл '{output_txt}'.")
    except OSError as e:
        print(f"Помилка збереження файлу '{output_txt}': {e}")


# 5. Основна функція та діалог із користувачем
def main():
    file_path = input("Введіть шлях до текстового файлу [garden.txt]: ").strip()
    if not file_path:
        file_path = "garden.txt"

    try:
        top_n = int(input("Скільки найчастіших слів показати [10]: ").strip() or "10")
        if top_n <= 0:
            raise ValueError
    except ValueError:
        print("Некоректне число, використано значення за замовчуванням: 10.")
        top_n = 10

    bg = input("Фон хмари слів (white / black) [white]: ").strip().lower()
    if bg not in ("white", "black"):
        bg = "white"

    print("Зчитування та оброблення тексту...")
    raw_text = read_text_from_file(file_path)
    if raw_text is None:
        return

    freq_dist, info = analyze_garden_text(raw_text)
    if freq_dist is None:
        return

    top_words = freq_dist.most_common(top_n)

    print("\n--- Результати аналізу ---")
    print(f"Тематика: {info['topic']}")
    print(f"Речень: {info['sentences']} | Слів після очищення: {info['total_words']} | Унікальних: {info['unique_words']}")
    print(f"Ключових слів садівництва: {info['garden_hits']} ({info['share']}%)")
    print("Найчастіші слова:")
    for word, count in top_words:
        print(f"  {word} — {count}")

    build_wordcloud(freq_dist, output_img="garden_wordcloud.png", bg_color=bg)
    save_results_to_txt(info, top_words, output_txt="garden_result.txt")
    print("Зображення збережено у 'garden_wordcloud.png'.")


if __name__ == "__main__":
    main()