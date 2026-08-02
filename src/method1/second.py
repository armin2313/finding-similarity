import pandas as pd
from ipykernel.compiler import get_file_name
from matplotlib import get_data_path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# reading CSV file
df = pd.read_csv("../../data/imdb_top_1000.csv")

df = df[['Series_Title','Genre','Director','Star1','Star2','Star3','Star4']]

df['cast'] = df['Genre']+" "+df['Director']+" "+df['Star1']+" "+df['Star2']+" "+df['Star3']+" "+df['Star4']

new_df = df.drop(columns=['Genre','Director','Star1','Star2','Star3','Star4'])

cv=CountVectorizer(max_features=1000,stop_words='english')
vector = cv.fit_transform(new_df['cast'].values.astype('U')).toarray()

similarity=cosine_similarity(vector)

def recommending_system(movies):
    index=new_df[new_df['Series_Title']==movies].index[0]
    distance = sorted(list(enumerate(similarity[index])),reverse=True,key=lambda vector:vector[1])
    for i in distance[0:5]:
        print(i[0], new_df.iloc[i[0]].Series_Title)



