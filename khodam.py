

import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv("EuroRail_Survey.csv")


# Age

# # before changing 
# plt.hist(data['Age'], bins=10, edgecolor='black')
# plt.title('Tozie Seni')
# plt.xlabel('Age')
# plt.ylabel('Tedad Afrad')
# plt.show()

# # برای بدست اوردن میانگین و میانه و متوجه شدن یکنواخت /غیر یکنواخت بودن ان
# print(data["Age"].describe())


# #  .استفاده از کات به دلیل  یکنواخت بودن و پرینت کردن تعداد در هر بازه و نشان دادن روی نمودار 
data['Age_cut'] = pd.cut(data['Age'], bins=8, labels=False)
print(data['Age_cut'].value_counts().sort_index())


plt.figure(figsize=(8,4))
data['Age_cut'].value_counts().sort_index().plot(kind='bar', edgecolor='black')
plt.title('Tozi Dadeha pas az qcut ba q=8')
plt.xlabel('Baze ha')
plt.ylabel('Tedad Dadeha')
plt.show()


#Trip Distance

# before changing 
# plt.hist(data['Trip Distance'], bins=10, edgecolor='black')
# plt.title('Tozi Trip Distance')
# plt.xlabel('Trip Distance')
# plt.ylabel('Tedad Dadeha')
# plt.show()

print(data["Trip Distance"].describe())


data['TripDistance_qcut'] = pd.qcut(data['Trip Distance'], q=8, labels=False, duplicates='drop')

print(data['TripDistance_qcut'].value_counts().sort_index())

plt.figure(figsize=(8,4))
data['TripDistance_qcut'].value_counts().sort_index().plot(kind='bar', edgecolor='black')
plt.title('Tozi Dadeha pas az qcut ba q=8')
plt.xlabel('Baze')
plt.ylabel('Tedad Dadeha')
plt.show()


# Departure Delay in Minutes

# before changing
# plt.hist(data['Departure Delay in Minutes'], bins=10, edgecolor='black')
# plt.title('Tozi Departure Delay in Minutes')
# plt.xlabel('Departure Delay in Minutes')
# plt.ylabel('Tedad Dadeha')
# plt.show()

print(data["Departure Delay in Minutes"].describe())

data['DepartureDelay_qcut'] = pd.qcut(
    data['Departure Delay in Minutes'], 
    q=8, 
    labels=False, 
    duplicates='drop'
)

print(data['DepartureDelay_qcut'].value_counts().sort_index())

plt.figure(figsize=(8,4))
data['DepartureDelay_qcut'].value_counts().sort_index().plot(kind='bar', edgecolor='black')
plt.title('Tozi Dadeha pas az qcut ba q=8')
plt.xlabel('Baze')
plt.ylabel('Tedad Dadeha')
plt.show()


# Arrival Delay in Minutes

# before changing
# plt.hist(data['Arrival Delay in Minutes'], bins=10, edgecolor='black')
# plt.title('Tozi Arrival Delay in Minutes')
# plt.xlabel('Arrival Delay in Minutes')
# plt.ylabel('Tedad Dadeha')
# plt.show()

print(data["Arrival Delay in Minutes"].describe())


data['ArrivalDelay_qcut'] = pd.qcut(
    data['Arrival Delay in Minutes'], 
    q=8, 
    labels=False, 
    duplicates='drop'
)

print(data['ArrivalDelay_qcut'].value_counts().sort_index())

plt.figure(figsize=(8,4))
data['ArrivalDelay_qcut'].value_counts().sort_index().plot(kind='bar', edgecolor='black')
plt.title('Tozi Dadeha pas az qcut ba q=8')
plt.xlabel('Baze')
plt.ylabel('Tedad Dadeha')
plt.show()





# find the unique amount of features

# print(len(sorted(list(data["Age"].unique())))) #76
# print(len(sorted(list(data["Departure Delay in Minutes"].unique()))))  #466
# print(len(sorted(list(data["Arrival Delay in Minutes"].unique())))) #473
# print(len(sorted(list(data["Trip Distance"].unique())))) #5396
# print(len(sorted(list(data["Type of Trip"].unique()))))
# print((list(data["nation"].unique())))

# find the variety of values in satisfaction
# print(data['satisfaction'].value_counts())
































































