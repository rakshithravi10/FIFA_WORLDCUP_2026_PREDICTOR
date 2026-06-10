import pandas as pd

teams_and_ranks = [
    ("Argentina", 1, 1860), ("France", 2, 1840), ("Spain", 3, 1830), ("England", 4, 1800),
    ("Brazil", 5, 1780), ("Portugal", 6, 1740), ("Netherlands", 7, 1740), ("Belgium", 8, 1730),
    ("Germany", 9, 1650), ("Croatia", 10, 1650), ("USA", 11, 1640), ("Colombia", 12, 1630),
    ("Morocco", 13, 1630), ("Mexico", 14, 1620), ("Uruguay", 15, 1600), ("Japan", 16, 1600),
    ("Senegal", 17, 1590), ("Iran", 18, 1580), ("Switzerland", 19, 1560), ("South Korea", 20, 1560),
    ("Australia", 21, 1550), ("Austria", 22, 1550), ("Sweden", 23, 1530), ("Ecuador", 24, 1530),
    ("Turkey", 25, 1500), ("Czechia", 26, 1500), ("Algeria", 27, 1480), ("Panama", 28, 1470),
    ("Norway", 29, 1460), ("Tunisia", 30, 1450), ("Canada", 31, 1450), ("Egypt", 32, 1440),
    ("Ivory Coast", 33, 1440), ("Qatar", 34, 1430), ("Saudi Arabia", 35, 1430), ("Scotland", 36, 1420),
    ("Bosnia and Herzegovina", 37, 1400), ("Paraguay", 38, 1400), ("South Africa", 39, 1390), 
    ("Ghana", 40, 1380), ("Uzbekistan", 41, 1380), ("Iraq", 42, 1350), ("DR Congo", 43, 1350), 
    ("Cape Verde", 44, 1340), ("Jordan", 45, 1340), ("Haiti", 46, 1330), ("Curacao", 47, 1320), 
    ("New Zealand", 48, 1300)
]

data = []
for t, r, p in teams_and_ranks:
    data.append({"date": "2026-06-01", "country": t, "rank": r, "total_points": p})

df = pd.DataFrame(data)
df.to_csv("data/raw/fifa_rankings.csv", index=False)
print("Saved 48 teams to data/raw/fifa_rankings.csv")
