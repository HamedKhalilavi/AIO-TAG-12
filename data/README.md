# Datasets Guide | راهنمای دیتاست‌ها

این پوشه شامل دیتاست‌های پروژه جهت تحلیل، آموزش و اجرای سیستم کشف ارتباطات پنهان در ایمیل‌ها است.

---

## 📂 ۱. دیتاست‌های موجود در مخزن (آماده به کار در گیت)

تمامی فایل‌های زیر کمتر از حد مجاز گیت‌هاب (۱۰۰ مگابایت) بوده و مستقیماً داخل گیت قرار دارند تا هر یک از اعضای تیم پس از کلون کردن ریپازیتوری بتوانند بلافاصله پروژه را اجرا کنند:

| نام فایل | فرمت | تعداد رکورد | حجم | توضیحات |
| :--- | :--- | :--- | :--- | :--- |
| **`data/Cleaned/enterprise_phoenix_5842.csv`** | CSV | ۵,۸۴۲ ایمیل | ~۱.۸ مگابایت | دیتای مرجع داشبورد ۱ (شامل پروژه‌های Phoenix، ۸ کارمند اصلی، ماتریس ارتباطات و ناهنجاری‌ها) |
| **`data/Cleaned/enterprise_phoenix_5842.parquet`** | Parquet | ۵,۸۴۲ ایمیل | ~۳۳۰ کیلوبایت | نسخه فشرده با بارگذاری میلی‌ثانیه‌ای |
| **`data/Cleaned/enterprise_intelligence_12426.csv`** | CSV | ۱۲,۴۲۶ ایمیل | ~۴.۲ مگابایت | دیتای مرجع داشبورد ۲ (شامل ۳۴۷ نفر، ۵,۳۲۸ پیوند ارتباطی، ۸ موضوع LDA و نمودار زمانی) |
| **`data/Cleaned/enterprise_intelligence_12426.parquet`** | Parquet | ۱۲,۴۲۶ ایمیل | ~۵۲۰ کیلوبایت | نسخه فشرده با بارگذاری میلی‌ثانیه‌ای |
| **`data/enron_sample_10k.csv`** | CSV | ۱۰,۰۰۰ ایمیل | ~۱۸.۵ مگابایت | نمونه استاندارد و قابل استفاده از ایمیل‌های واقعی شرکت Enron |
| **`data/Apache_emails.csv`** | CSV | ۴۰۰ ایمیل | ~۳.۱ مگابایت | ایمیل‌های فنی پروژه‌های آپاچی |

---

## ⚠️ ۲. چرا فایل‌های دیتای خام کامل (۲.۴ گیگابایت) در گیت نیستند؟

گیت‌هاب یک **محدودیت سخت‌گیرانه ۱۰۰ مگابایتی برای هر فایل (`GitHub 100MB File Size Limit`)** دارد:
1. فایل خام کامل `enron_emails.csv` حجمش **۱.۱۴ گیگابایت (۱,۱۴۴ مگابایت)** است (بیش از ۱۱ برابر حد مجاز گیت‌هاب!).
2. فایل فشرده `Sinabis_1M_emails_manifest.zip` حجمش **۳۵۳ مگابایت** است.
3. ۱۳ فایل پارکت مربوط به مجموعه ۱ میلیون ایمیل Sinabis در مجموع **۹۰۰ مگابایت** است.

اگر فایل‌های بالای ۱۰۰ مگابایت کامیت می‌شدند، گیت‌هاب دستور `git push` را با خطای زیر بلاک و رد می‌کرد:
```text
remote: error: File data/New folder/enron_emails.csv is 1144.58 MB; this exceeds GitHub's file size limit of 100.00 MB
remote: error: GH001: Large files detected.
```
به همین دلیل، داده‌های خام در `.gitignore` نادیده گرفته شده‌اند و در عوض **نسخه‌های نمونه کامل و بهینه‌سازی‌شده CSV و Parquet** داخل گیت قرار گرفتند تا برنامه بدون هیچ مشکلی کار کند.

---

## 🔗 ۳. لینک‌های دانلود دیتاست‌های خام کامل (در صورت نیاز به نسخه حجیم)

اگر عضوی از تیم تمایل به بررسی یا آموزش روی تمام ۱.۲۵ میلیون ایمیل یا فایل ۱.۱۴ گیگابایتی Enron دارد:

1. **دیتاست Sinabis Oil (۱.۲۵ میلیون ایمیل مصنوعی تجاری):**
   - مخزن در HuggingFace: [https://huggingface.co/datasets/sinabis-oil/sinabis-1m-synthetic-emails](https://huggingface.co/datasets/sinabis-oil/sinabis-1m-synthetic-emails)
   - دانلود از طریق پایتون:
     ```python
     from datasets import load_dataset
     dataset = load_dataset("sinabis-oil/sinabis-1m-synthetic-emails")
     ```

2. **دیتاست کامل Enron Email Corpus (۱.۱۴ گیگابایت):**
   - لینک Kaggle: [https://www.kaggle.com/datasets/wcukierski/enron-email-dataset](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset)
   - لینک دانشگاه کارنگی ملون (CMU): [https://www.cs.cmu.edu/~enron/](https://www.cs.cmu.edu/~enron/)
