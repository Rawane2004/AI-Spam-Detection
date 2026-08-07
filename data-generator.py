import random
import pandas as pd

spam_messages = [
    "Congratulations! You won $5000",
    "اضغط هنا لاستلام جائزتك",
    "اربح سيارة الآن",
    "تم اختيارك للفوز بجائزة",
    "Free iPhone, click now"
]

ham_messages = [
    "السلام عليكم",
    "موعد الاجتماع الساعة 2",
    "كيف حالك؟",
    "See you tomorrow",
    "Your order has been delivered"
]

rows = []

for i in range(1000):

    if random.random() < 0.5:
        message = random.choice(spam_messages)
        label = "Spam"
    else:
        message = random.choice(ham_messages)
        label = "Not Spam"

    rows.append({
        "ID": i + 1,
        "Message": message,
        "Label": label
    })

df = pd.DataFrame(rows)

df.to_csv("data/spam_dataset.csv", index=False)

print("Dataset Created Successfully")