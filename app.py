#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().run_line_magic('pip', 'install pandas numpy matplotlib seaborn scikit-learn')


# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# In[4]:


df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df.head()


# In[5]:


print("Dataset Shape:", df.shape)

df.info()

df.isnull().sum()


# In[6]:


# Remove unnecessary customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print(df.isnull().sum())


# In[8]:


df["TotalCharges"] = df["TotalCharges"].fillna(0)


# In[9]:


df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

df = pd.get_dummies(df, drop_first=True, dtype=int)

df.head()


# In[10]:


X = df.drop("Churn", axis=1)
y = df["Churn"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)


# In[11]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape)
print("Testing records:", X_test.shape)


# In[12]:


from sklearn.pipeline import make_pipeline

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)


# In[13]:


y_pred = model.predict(X_test)

print(y_pred[:20])


# In[14]:


print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# In[15]:


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Churn Confusion Matrix")

plt.show()


# In[16]:


new_customer = X_test.iloc[[0]]

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Customer is likely to churn")
else:
    print("Customer is likely to stay")


# In[17]:


probability = model.predict_proba(new_customer)

print("Stay probability:", probability[0][0])
print("Churn probability:", probability[0][1])


# In[18]:


import joblib

joblib.dump(model, "customer_churn_model.pkl")

print("Model saved successfully!")

