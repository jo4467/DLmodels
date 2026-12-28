import os, re, urllib.request as u

os.makedirs("books", exist_ok=True)
h = u.urlopen("https://www.gutenberg.org/browse/scores/top").read().decode()
h = h.split('id="books-last30"')[1]
ids = list(dict.fromkeys(re.findall(r"/ebooks/(\d+)", h)))[:100]
for i in ids:
    try:
        d = u.urlopen(f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt").read()
        open(f"books/{i}.txt", "wb").write(d)
        print(i, len(d))
    except Exception as e:
        print(i, e)
