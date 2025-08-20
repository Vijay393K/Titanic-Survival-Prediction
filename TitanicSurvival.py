import pandas as pd 
pd.set_option('display.max_columns',None)
pd.set_option('display.max_rows',100)
d=pd.read_csv(r"C:\Users\priya\OneDrive\Desktop\Pandas_dataset\Titanic-Dataset.csv")
df=pd.DataFrame(d)

print(df.head)

df.info()
#Filling the missing values
df['Age'].fillna(df['Age'].mean(),inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0],inplace=True)
df.info()
df.drop('Cabin',axis=1,inplace=True)#for row axis is 0
df.info()
#let's convert the gender into 0 & 1 inplace of male and Female
df['Sex'].fillna(df['Sex'].mode()[0],inplace=True)

print(df.head())
df['Sex']=df['Sex'].map({'male':0,'female':1})
df=pd.get_dummies(df,columns=['Embarked'],drop_first=True)
df.drop(['Name','Ticket','PassengerId'],axis=1,inplace=True)
df.info()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix
df.info()
print(df.head())
#let's take the data
x=df.drop('Survived',axis=1)
y=df['Survived']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train )
y_pred=model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
print('model accuarcy',accuracy)
print(df.head())










