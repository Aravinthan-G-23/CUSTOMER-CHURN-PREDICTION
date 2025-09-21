import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt

df = pd.read_csv("Churn_Modelling.csv")
df.head()
df.isnull().sum()
df.drop_duplicates(inplace=True)
df.shape
df.describe()
sns.countplot(data=df, x='Exited' , color='pink')
plt.xlabel("Exited")
plt.ylabel("Count")
plt.title("Count of Exited vs Non-Exited Customers")
plt.show()
df['Exited'].value_counts()
sns.set_style("whitegrid")   
sns.set_palette("husl")     

sns.countplot(x='Gender', hue='Exited', data=df)
plt.show()

fig, ax = plt.subplots(figsize=(8,6), facecolor="#2E2E2E")  

sns.countplot(x='Geography', hue='Exited', data=df, ax=ax, palette=['#00C9A7','#FF6B6B'])


ax.set_facecolor("#1C1C1C")


ax.set_title("Exited vs Non-Exited by Geography", color="white", fontsize=14)
ax.set_xlabel("Geography", color="white")
ax.set_ylabel("Count", color="white")


ax.tick_params(colors="white")


leg = ax.legend()
for text in leg.get_texts():
    text.set_color("white")

plt.show()
df = df.drop(['CustomerId' , 'RowNumber'],axis=1)
df.shape
df.head()
x = df.drop('Exited',axis=1)
y=df.Exited
x.head()
y.head()
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

scaler = StandardScaler()
x_feature = scaler.fit_transform(x)

x_feature[0]
xtrain,xtest,ytrain,ytest=train_test_split(x_feature,y,test_size=0.3,random_state=43)
xtrain.shape
ytrain.shape
ytest.shape
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(xtrain,ytrain)
LogisticRegression()
predict = lr.predict (xtest)
for i in predict[0:15]:
    if i ==0:
        print("Customer will not Churn")
    else:
        print("Customer will churn")
print(lr.score(xtest,ytest)*100,'%')
from sklearn.metrics import accuracy_score
accuracy_score(ytest,predict)
from sklearn.metrics import confusion_matrix
Cm = confusion_matrix(ytest, predict)

plt.figure(figsize=(6,4))
sns.heatmap(Cm, annot=True,
            fmt='d',cmap="coolwarm",
            annot_kws={'size': 12, 'weight': 'bold'},
            cbar=False)

plt.title("Confusion Matrix", fontsize=14, weight='bold')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()
from sklearn.metrics import classification_report
print(classification_report(ytest,predict))
