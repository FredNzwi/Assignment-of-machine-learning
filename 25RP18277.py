#!/usr/bin/env python
# coding: utf-8

# In[15]:


import pandas as pd
import numpy as np

file_path = r"C:\Users\user\Downloads\Housing.xls"
df = pd.read_csv(file_path)
df_original = df.copy()
df


# In[14]:


data_path = r'Housing.xls'
alt_csv = r'house.csv'
if not os.path.exists(data_path) and os.path.exists(alt_csv):
    data_path = alt_csv
    print(f'Housing.xls not found — falling back to CSV at {data_path}')
else:
    print('Using dataset at:', data_path)


# In[16]:


numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[numeric_cols].describe(percentiles=[0.01, .05, .10, .25, .5, .75, .90, .95, .99])

summary_stats = df[numeric_cols].describe().T
summary_stats["median"] = df[numeric_cols].median()
summary_stats["skew"] = df[numeric_cols].skew()
summary_stats["kurtosis"] = df[numeric_cols].kurtosis()
summary_stats


# In[17]:


df2 = df.copy()

for col in df2.columns:
    if df2[col].isnull().sum() == 0:
        continue
    if df2[col].dtype in ['int64','float64']:
        if abs(df2[col].skew()) > 1:
            df2[col] = df2[col].fillna(df2[col].median())
        else:
            df2[col] = df2[col].fillna(df2[col].mean())
    else:
        df2[col] = df2[col].fillna(df2[col].mode()[0])

df2.isnull().sum()


# In[20]:


df3 = df2.drop_duplicates().reset_index(drop=True)
df3.shape


# In[21]:


df4 = df3.copy()

for col in df4.select_dtypes(include="object"):
    df4[col] = df4[col].astype(str).str.strip()
    df4[col] = df4[col].replace({"N/A":np.nan, "NA":np.nan, "None":np.nan})

for col in df4.select_dtypes(include="object"):
    sample = df4[col].dropna().astype(str).head(50)
    num_like = sample.str.replace(',','').str.replace('$','').str.replace('.','').str.isdigit()
    if num_like.mean() > 0.6:
        df4[col] = df4[col].str.replace(',','').str.replace('$','')
        df4[col] = pd.to_numeric(df4[col], errors="coerce")

df4.dtypes


# In[23]:


def iqr_outliers(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return lower, upper

for col in ['price','area']:
    lower, upper = iqr_outliers(df[col])
    outliers = df[(df[col] < lower) | (df[col] > upper)].shape[0]
    print(f'{col} IQR bounds: {lower:.2f} - {upper:.2f} — outliers: {outliers}')


# In[24]:


fig, axes = plt.subplots(2,2,figsize=(12,8))
sns.boxplot(df['price'], ax=axes[0,0])
axes[0,0].set_title('Price - Boxplot')
sns.histplot(df['price'], ax=axes[0,1], kde=True)
axes[0,1].set_title('Price - Histogram')
sns.boxplot(df['area'], ax=axes[1,0])
axes[1,0].set_title('Area - Boxplot')
sns.histplot(df['area'], ax=axes[1,1], kde=True)
axes[1,1].set_title('Area - Histogram')
plt.tight_layout()


# In[25]:


from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

df6 = df5.copy()
numeric_cols = df6.select_dtypes(include=[np.number]).columns

scalers = {
    "std": StandardScaler(),
    "minmax": MinMaxScaler(),
    "robust": RobustScaler()
}

for name, scaler in scalers.items():
    scaled = scaler.fit_transform(df6[numeric_cols])
    scaled_df = pd.DataFrame(scaled, columns=[f"{c}_{name}" for c in numeric_cols])
    df6 = pd.concat([df6, scaled_df], axis=1)

df6.head()


# In[26]:


cat_cols = df6.select_dtypes(include="object").columns.tolist()
df7 = df6.copy()


from sklearn.preprocessing import LabelEncoder
for col in cat_cols:
    if df7[col].nunique() == 2:
        df7[col+"_label"] = LabelEncoder().fit_transform(df7[col])


for col in cat_cols:
    if 2 < df7[col].nunique() <= 10:
        df7 = pd.concat([df7, pd.get_dummies(df7[col], prefix=col)], axis=1)


def binary_hash_encoder(series, n_bits=8):
    hashed = series.fillna("NA").apply(lambda x: abs(hash(x)) % (2**n_bits))
    bin_df = hashed.apply(lambda x: list(map(int,list(f"{x:0{n_bits}b}"))))
    return pd.DataFrame(bin_df.tolist(),
                        columns=[f"{series.name}_bit_{i}" for i in range(n_bits)])

for col in cat_cols:
    if 10 < df7[col].nunique() <= 50:
        df7 = pd.concat([df7, binary_hash_encoder(df7[col])], axis=1)


ordinal_columns = [c for c in cat_cols if any(x in c.lower() 
                                              for x in ['level','rating','quality','grade'])]
for col in ordinal_columns:
    mapping = {cat: i for i, cat in enumerate(sorted(df7[col].dropna().unique()))}
    df7[col+"_ord"] = df7[col].map(mapping)


target = "price"

def target_encode(df, column, target, smoothing=10):
    agg = df.groupby(column)[target].agg(['mean','count'])
    global_mean = df[target].mean()
    agg["smooth"] = (agg["count"]*agg["mean"] + smoothing*global_mean) / (agg["count"] + smoothing)
    return df[column].map(agg["smooth"])

for col in cat_cols:
    if df7[col].nunique() > 1:
        df7[col + "_target"] = target_encode(df7, col, target)

df7.head()


# In[30]:


df7.to_csv("cleaned_housing.csv", index=False)
df7.head()


# In[31]:


df.to_csv('cleaned_house_data.csv', index=False)
print("Preprocessing complete. File saved as 'cleaned_house_data.csv'.")


# In[ ]:




