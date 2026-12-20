# رادار الأسهم

تنبيهات تحليل فني ومالي لأسهم مختارة من بيانات Finviz Elite، تصل على تيليجرام، مع لوحة على GitHub Pages.

- `config.json` — الأسهم والفريمات والأوزان وتشغيل الاستراتيجيات.
- `strategies.py` — الاستراتيجية الجاهزة واستراتيجيتك الخاصة.
- `scanner.py` — الماسح (يشتغل من GitHub Actions كل دقيقة وقت السوق الأمريكي).
- `index.html` — اللوحة.

## الأسرار المطلوبة (Settings → Secrets and variables → Actions)
- `FINVIZ_TOKEN`
- `TELEGRAM_TOKEN`
- `TELEGRAM_CHAT_ID`

## تشغيل يدوي
Actions → Stock scanner → Run workflow → اختر `test` أو `chatid`.

> مؤشرات مساعدة وليست توصية استثمارية.
