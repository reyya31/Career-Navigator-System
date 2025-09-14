import pandas as pd
import random

subjects = ['AI', 'Web Development', 'Networking', 'Database', 'DSA']

# Combined soft and hard skills in one line
skills = ['Coding', 'Leadership', 'Problem Solving', 'Designing', 'Communication', 'HTML', 'CSS']

interests = ['Design', 'Coding', 'Management', 'Data Analysis', 'Machine Learning']
careers = ['UI/UX Designer', 'Web Developer', 'Project Manager', 'Data Analyst', 'AI/ML Engineer']

data = []

for _ in range(7000):  # generate 7K additional records
    subj = random.sample(subjects, 2)
    skl = random.sample(skills, 3)
    intr = random.choice(interests)
    career = random.choice(careers)
    data.append({
        'subjects': ', '.join(subj),
        'skills': ', '.join(skl),
        'interest': intr,
        'recommended_career': career
    })

df_new = pd.DataFrame(data)
