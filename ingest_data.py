import pandas as pd
import random
from sklearn.preprocessing import StandardScaler
# 'raw_data.csv' contains information about our customer base and are classified into different groups.
# We'll read it and output a cleaned version 'clean_data.csv'

def main():
    df = pd.read_csv("raw_data.csv")
    # Basic cleaning
    df.dropna(inplace=True)
    df.drop(columns = ['CustomerID'])
    
    #Deliberate Messing with the Dataset
    minAge, minTenure, minSpend, minProducts = df['Age'].min(), df['TenureYears'].min(), df['MonthlySpend'].min(), df['NumProducts'].min()
    maxAge, maxTenure, maxSpend, maxProducts = df['Age'].max(), df['TenureYears'].max(), df['MonthlySpend'].max(), df['NumProducts'].max()
    for index, row in df.iterrows():
        df.loc[index, 'Age'] = random.randint(minAge, maxAge)
        df.loc[index, 'TenureYears'] = random.randint(minTenure, int(maxTenure))
        df.loc[index, 'MonthlySpend'] = random.randint(int(minSpend), int(maxSpend))
        df.loc[index, 'NumProducts'] = random.randint(minProducts, maxProducts)
    
    
    col_to_standardize =['Age', 'TenureYears', 'MonthlySpend', 'NumProducts']
    scaler = StandardScaler()
    df[col_to_standardize] = scaler.fit_transform(df[col_to_standardize])
    
    # Save
    df.to_csv("clean_data.csv", index=False)
    print("Data ingestion complete: clean_data.csv created")

if __name__ == "__main__":
    main()