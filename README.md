# Predictive-Maintenance-for-Manufacturing-Equipment-Building-a-Model

# Predictive Maintenance for Manufacturing Equipment

## Building a Model to Predict when Machinery and Equipment Need Maintenance to Reduce Downtime and Production Costs

from google.colab import drive
drive.mount('/content/drive')

## 1. Import packages

Here, we import all of the packages that will be needed for this project.

import pandas as pd # For data manipulation
import numpy as np # For mathematical computations
import matplotlib.pyplot as plt # For visualizations
import seaborn as sns # For visualizations
from sklearn.preprocessing import StandardScaler # For scaling data
from sklearn.tree import DecisionTreeRegressor # For building ML models
from sklearn.model_selection import train_test_split # For splitting datasets
from sklearn.metrics import (mean_squared_error, # For evaluating ML models
                             mean_absolute_percentage_error)
from xgboost import XGBRegressor

## 2. Data Overview

Here, we will be doing a few things, which include:
- Loading the dataset to the Python environment,
- Viewing the data to see what it looks like,
- Get a good understanding of the variables/features in the dataset,
- See the range of values in the dataset.

We will begin by loading the dataset.

df = pd.read_csv('Dataset.csv')

Now, we want to see how the dataset looks like. We are going to be looking at just the first few ros of the dataset.

df.head()

Now that we have seen what the data looks like, it's really important to properly understand what the features in that dataset represent. We will give a brief explanation for each feature below:

- `Equipment_ID`: A unique identifier for each piece of equipment.
- `Temperature`: This represents the temperature reading from sensors installed on the equipment, in degree Celsius.
- `Pressure`: Pressure readings from sensors on the equipment in psi.
- `Vibration`: Vibration levels measured by sensors, in millimeters per second.
- `Humidity`: The relative humidity level in the environment where the equipment operates as a percentage.
- `Flow_Rate`: This feature represents the rate at which a fluid or substance like air or water flows through the equipment in cubic metres per second.
- `Power_Consumption`: The amount of power consumed by the equipment in kW.
- `Oil_Level`: The oil level within the equipment as a percentage of the maximum oil possible oil level.
- `Voltage`: Voltage levels supplied to the equipment in Volts.
- `Maintenance_Type`: Describes the type of maintenance performed on the equipment. It can be "Preventive" for scheduled maintenance or "Corrective" for unplanned repairs.
- `Failure_Cause`: Indicates the cause of equipment failure when applicable. It can be "Mechanical Failure," "Electrical Failure," or "Sensor Malfunction," among others.
- `Maintenance_Cost`: Represents the cost in USD incurred for performing maintenance on the equipment. It includes parts replacement, labor costs, and other associated expenses.
- `Production_Volume`: The volume or quantity of products produced by the equipment in a day.
- `Planned_Downtime_Hours`: The planned or scheduled downtime in hours for the equipment. It represents the time when the equipment is intentionally taken offline for maintenance or other purposes.
- `Shifts_Per_Day`: The number of shifts or work periods in a day during which the equipment is in operation.
- `Production_Days_Per_Week`: The number of days per week during which the equipment is scheduled for production. It can vary based on the company's production schedule.
- `Installation_Date`: The date the equipment was installed.
- `Failure_Date`: The date when equipment failure occurred.
- `Maintenance_Date`: The date when maintenance was performed on the equipment. It helps in tracking maintenance history.

The next thing we are going to look at now, is a quick overview of the paramters of the dataset. We're just going to try to see the range or max/min values in the dataset.

df.describe()

And for categorical variables.

df[['Maintenance_Type', 'Failure_Cause']].describe(include='object')

The tables above contains values that describe some of the statistic that can basically desribe the features of the dataset, and help us understand the features better. Here's what each value here represents:
- `count`: The total number of values in each column.
- `unique`: The most common value's frequency.
- `top`: The most common value.
- `freq`: The most common value's frequency.
- `mean`: Gives the average value in each column.
- `std`: This is the standard deviation of the values in the column.
- `min`: This is the minimum value in each column.
- `25%`: The 25th percentile of each column.
- `50%`: This is the median value ofo each column.
- `75%`: This is the 75th percentile of each column.
- `max`: The maximum value in each column.

And lastly, we see the datatypes of the features in the dataset. This will also help us know the kind of data we have.

df.dtypes

From the result we have above, columns with datatypes as `int64` and `float64` are numerical columns. And columns with their datatype as `object` may contain categorical variables, dates or some other variable.

## 3. Data Preprocessing

Here, we look at the dataset and identify whether or not there are problems with the dataset, this include missing values and duplicates.
- **Missing values**: This will be checked for and removed. This will be done because we don't want to run into issues that may come up later when we are performing some Pandas or mathematical operations on our dataset which could lead to errors like `TypeError` or `ValueError`, or some other form or `Exception`. This issues arise because of the way missing values are expressed/represented in Pandas (as `NaN`).
- **Duplicate values**: Duplicate rows will be checked for and handled. This will be done because we don't want to run into some wrong conclusions when we are working with the dataset. E.g. if we want to check the total number of maintenance carried out from this dataset, it is logical to check for the number of rows in the dataset in order to get this. However, if our dataset has duplicate rows, then this will obviously lead to the wrong conclusions. Another reason we remove duplicate columns is to ensure that if we we want to build an ML model with the data, the model does not get to see a particular sample of the dataset multiple times.

We will check for these, and fix them if they are present in the dataset.

Let's begin by checking each of the columns for missing values.

df.isna().any()

As we can see, since all the results are false, there are no missing values in the dataset.

The next thing we are going to check for is duplicates in the dataset.

df.duplicated().any()

As we can see in the `True` result, some rows are duplicated in the dataset. We are going to remove the duplicate rows now.

df.drop_duplicates(inplace=True)

We have now dropped the duplicated rows. We will now confirm that the duplicated rows have been removed.

df.duplicated().any()

As seen in the `False` result, the duplicated rows have now been removed.

## 4. Exploratory Data Analysis

Here, the aim is to properly understand the dataset and its conetents. We want to properly dive in and fully explore. We will be performing both univariate and bivariate analysis on the dataset.

### 4.1. Univariate Analysis

Here, we will be looking at the features one after the other in order to properly understand their features and properties. We will look at the categorical and numerical variables one after the other.

We will begin now with the analysis of the numerical variables in the dataset. The numerical variables in the dataset include:
- `Equipment_ID`,
- `Temperature`,
- `Pressure`,
- `Vibration`,
- `Humidity`,
- `Flow_Rate`,
- `Power_Consumption`,
- `Oil_Level`,
- `Voltage`,
- `Maintenance_Cost`,
- `Production_Volume`,
- `Planned_Downtime_Hours`,
- `Shifts_Per_Day`,
- `Production_Days_Per_Week`.

numerical_columns = df.select_dtypes(include=['int64', 'float64']).drop(columns=['Equipment_ID']).columns.tolist()

sns.set(style="whitegrid")

n_plots = len(numerical_columns)

fig, ax = plt.subplots(n_plots, 2, figsize=(15, 60))

for i, col in enumerate(numerical_columns):
    # Histogram
    sns.histplot(df[col], bins=30, ax=ax[i][0], kde=True)
    ax[i][0].set_title(f'Histogram of {col}')

    # Boxplot
    sns.boxplot(x=df[col], ax=ax[i][1])
    ax[i][1].set_title(f'Boxplot of {col}')

plt.tight_layout()
plt.show()

From the plots above we can note a few things.

- **Distribution of** `Temperature`: The temperature is centred around 85 degrees Celsius. It forms some something that is best described as a normal distribution.
- **Distribution of** `Pressure`: The pressure is centred around 35 psi. It almost looks like an 'unfinished' normal distribution.
- **Distribution of** `Vibration`: The vibration's distribution forms a normal curve that is centred around 1.5 mm/s.
- **Distribution of** `Humidity`: The vibration's distribution forms a normal curve that is centred around 0.50 (or 50 percent).
- **Distribution of** `Flow_Rate`: The vibration's distribution forms a normal curve that is centred around 10.0 cubic metres per second.
- **Distribution of** `Power_Consumption`: The vibration's distribution forms a normal curve that is centred around 300 kW.
- **Distribution of** `Oil_Level`: The vibration's distribution forms a normal curve that is centred around 0.5 or (50 percent).
- **Distribution of** `Voltage`: The vibration's distribution forms a normal curve that is centred around 220 V.
- **Distribution of** `Maintenance_Cost`: The maintenance cost per servicing/repair is centred around 550 USD.
- **Distribution of** `Production_Volume`: The production volume is also like a normal curve, centred around 270 per day.
- **Distribution of** `Planned_Downtime_Hours`: The planned downtime hours per repair varies between 0 to 8. With high concentrations around 3, 4, and 5.
- **Distribution of** `Shifts_Per_Day`: Most machines seems to have either 1, 2, or 3 shifts per day. And it is also mostly focused on 2.
- **Distribution of** `Production_Days_Per_Week`: Most machines seem to only produce for either 4, 5, or 6 days per week. It is also focused around the 5 day mark.

We will now go to the analysis of the categorical variables in the dataset. The categorial variables in the dataset include:
- `Maintenance_Cost`, and
- `Failure_Cause`.

categorical_columns = ['Maintenance_Type', 'Failure_Cause']

sns.set(style="whitegrid")

fig, axs = plt.subplots(1, 2, figsize=(15, 6))

for col, ax in zip(categorical_columns, axs.flat):
    df[col].value_counts().plot(kind='bar', ax=ax)
    ax.set_title(f'Distribution of {col}')
    # ax.set_xticks(rotation=45)

plt.tight_layout()
plt.show()

As seen from the plots:
- **Distribution of** `Maintenance_Type`: Both 'Preventive' and 'Corrective' were the only two forms of maintenance.
- **Distribution of** `Failure_Cause`: 'Electrical Failure' is the most dominant cause of failure, following it is 'Mechanical Failure' and 'Sensor Malfunction'.

### 4.2. Bivariate Analysis

Here, we aim to look at pairs of variables together to see how they are related.

We begin by looking at the relationship between `Maintenance_Cost` and other pareters. We want to check if there is some sort of relationship between the cost of maintenance and the distribution of some of the other data.

sns.set(style="whitegrid")

numerical_features = ['Temperature', 'Pressure', 'Vibration', 'Humidity', 'Flow_Rate',
                      'Power_Consumption', 'Oil_Level', 'Voltage',
                      'Production_Volume', 'Planned_Downtime_Hours']

fig, axes = plt.subplots(5, 2, figsize=(15, 20))
axes = axes.flatten()

for i, feature in enumerate(numerical_features):
    sns.scatterplot(x=feature, y='Maintenance_Cost', data=df, ax=axes[i])
    axes[i].set_title(f'Plot of {feature} and Maintenance_Cost')

plt.tight_layout()
plt.show()

From the plots, there doesn't seem to be any relationship between `Maintenance_Cost` and each of the following parameters: `Temperature`, `Pressure`, `Vibration`, `Humidity`, `Flow_Rate`, `Power_Consumption`, `Oil_Level`, `Voltage`, `Production_Volume`, and `Planned_Downtime_Hours`. The only thing to note here is the condentration of these parameters around certain points.

Next, we check for correlation between the numerical parameters of the dataset.

correlation = df[numerical_columns].corr()

plt.figure(figsize=(15, 10))

sns.heatmap(correlation, annot=True, fmt='.2f')
plt.title('Correlation plot of the numerical variables')
plt.show()

As we can see, there are varying correlations between some of the parameters. This is a good thing, because it means that we can model this data with Machine Learning.

Next we look at the relatioship between `Maintenance_Type` and each of the sensor data/columns. The aim is to check if there is some relationship between the senosor readings and the kind of maintenance that goes into the system.

sensor_columns = ['Temperature', 'Pressure', 'Vibration', 'Humidity', 'Flow_Rate',
                  'Power_Consumption', 'Oil_Level', 'Voltage']

plt.figure(figsize=(20, 12))

for i, column in enumerate(sensor_columns, 1):
    plt.subplot(2, 4, i)
    sns.boxplot(x=df['Maintenance_Type'], y=df[column])
    plt.title(f'{column} vs Maintenance_Type')

plt.tight_layout()
plt.show()

As can be seen, there is no significant difference between the kind of type of maintenance performed and the other variables `Temperature`, `Pressure`, `Vibration`, `Humidity`, `Flow_Rate`, `Power_Consumption`, `Oil_Level`, and `Voltage`.

Lastly, we look at the `Failure_Cause` and the other sensor data, to investigate any relationship between them.

plt.figure(figsize=(20, 12))

for i, column in enumerate(sensor_columns, 1):
    plt.subplot(2, 4, i)
    sns.boxplot(x=df['Failure_Cause'], y=df[column])
    plt.title(f'{column} vs Failure_Cause')

plt.tight_layout()
plt.show()

From these plots, there is also slight differences in the `Failure_Cause`, when compared with the other parameters `Temperature`, `Pressure`, `Vibration`, `Humidity`, `Flow_Rate`, `Power_Consumption`, `Oil_Level`, and `Voltage`.

## 5. Feature Engineering

Here, we are going to basically be preparing the data for modelling. In this case, we will be:
- Encoding categorical variables to numerical variables,
- Splitting the dataset into train and test sets, so that we can evaluate later on.

We will be preparing the data for multiple modelling, we will be preparing the data for:
- Predicting `Maintenance_Cost`, and
- Number of days till failure.

# Feature Engineeering: Maintenance Cost dataset
mc_df = df.drop(columns=['Installation_Date', 'Failure_Date', 'Maintenance_Date'])
mc_df = pd.get_dummies(mc_df)

mc_X = mc_df.drop(columns=['Maintenance_Cost'])
mc_y = mc_df['Maintenance_Cost']

mc_data = dict()
mc_data['X_train'], mc_data['X_test'], mc_data['y_train'], mc_data['y_test'] = train_test_split(mc_X, mc_y, test_size=0.3, random_state=42)
mc_data['columns'] = mc_X.columns # For later evalutions

ss = StandardScaler()
mc_data['X_train'] = ss.fit_transform(mc_data['X_train'])
mc_data['X_test'] = ss.transform(mc_data['X_test'])

# Feature Engineeering: Days till Failure dataset
dtf_df = df.copy()
dtf_df['Installation_Date'] = pd.to_datetime(dtf_df['Installation_Date'])
dtf_df['Failure_Date'] = pd.to_datetime(dtf_df['Failure_Date'])

dtf_df['Days_Till_Failure'] = pd.to_timedelta(dtf_df['Failure_Date'] - dtf_df['Installation_Date']).dt.days

dtf_df = dtf_df.drop(columns=['Installation_Date', 'Failure_Date', 'Maintenance_Date'])
dtf_df = pd.get_dummies(dtf_df)

dtf_X = dtf_df.drop(columns=['Days_Till_Failure'])
dtf_y = dtf_df['Days_Till_Failure']
dtf_data = dict()

dtf_data['X_train'], dtf_data['X_test'], dtf_data['y_train'], dtf_data['y_test'] = train_test_split(dtf_X, dtf_y, test_size=0.3, random_state=42)
dtf_data['columns'] = dtf_X.columns

ss = StandardScaler()
dtf_data['X_train'] = ss.fit_transform(dtf_data['X_train'])
dtf_data['X_test'] = ss.transform(dtf_data['X_test'])

## 6. Predicting Maintenance Cost

Here, we will be building a model to predict maintenance cost from the dataset. We will be doing this with `DecisionTreeRegressor`.

mc_model = DecisionTreeRegressor(max_depth=5)

mc_model.fit(mc_data['X_train'], mc_data['y_train'])

y_pred = mc_model.predict(mc_data['X_test'])

mc_rmse = mean_squared_error(mc_data['y_test'], y_pred)
mc_mape = mean_absolute_percentage_error(mc_data['y_test'], y_pred) * 100

print('RMSE:', mc_rmse)
print('MAPE:', mc_mape)

As we can see our model is doing absolutely well in this aspect.

## 7. Predicting Days Till Failure

Here, we will be building a model to estimat the time till failure occurs.

We will be trying out `DecisionTreeRegressor` and `XGBRegressor`.

Let's begin with `DecisionTreeRegressor`.

dtf_model_dt = DecisionTreeRegressor()

dtf_model_dt.fit(dtf_data['X_train'], dtf_data['y_train'])

y_pred = dtf_model_dt.predict(dtf_data['X_test'])

dtf_rmse = mean_squared_error(dtf_data['y_test'], y_pred)
dtf_mape = mean_absolute_percentage_error(dtf_data['y_test'], y_pred) * 100

print('RMSE:', dtf_rmse)
print('MAPE:', dtf_mape)

A MAPE of around 17 percent seems fair, but we are goint to try out `XGBRegressor` to see if we can make it better.

dtf_model_xgb = XGBRegressor(n_estimators=1000, max_depth=7)

dtf_model_xgb.fit(dtf_data['X_train'], dtf_data['y_train'])

y_pred = dtf_model_xgb.predict(dtf_data['X_test'])

dtf_rmse = mean_squared_error(dtf_data['y_test'], y_pred)
dtf_mape = mean_absolute_percentage_error(dtf_data['y_test'], y_pred) * 100

print('RMSE:', dtf_rmse)
print('MAPE:', dtf_mape)

We can now see that this model is now so much better than the previous one.

## 8. Conslusion

Looking the models we have built, we will now look at the `feature_importances_` of both models, to identify with parameters have the most effect on `Maintenance_Cost` and **Days till Failure**.

We will look at `Maintenance_Cost` first.

mc_fe = pd.DataFrame({'Columns': mc_data['columns'],
                      'Feature Importances': mc_model.feature_importances_})

mc_fe = mc_fe.sort_values(by='Feature Importances', ascending=False).reset_index(drop=True)
mc_fe.iloc[:10]

As we can see, from the feature importance here;
- **Mechanical Failure** in the equipment is the biggest contributor to maintenance cost.
- **Power Consumption** of the equipment is also another important factor in determining whether or not maintenance cost will be high or low.
- Whether or not there is a **Sensor Malfunction** also has some level of importance in determining the cost of maintenance.
- **Oil_Levels** in the equipment also has some slight importance, in terms of its overall relationship with the maintenance cost.

Next, we look at **Days till Failure**. We want to now see which paramters one should best look out for with trying to estimate days till failure of an equipment.

dtf_fe = pd.DataFrame({'Columns': dtf_data['columns'],
                      'Feature Importances': dtf_model_dt.feature_importances_})

dtf_fe = dtf_fe.sort_values(by='Feature Importances', ascending=False).reset_index(drop=True)
dtf_fe.iloc[:10]

As we can see, from the feature importance here;
- **Production_Volume**, which indicates the number of products produced by an equipment in a day, is an important factor that determines the days till the failure of an equipment.
- **Oil_Levels** in the equipment also has some importance, in terms of its overall relationship with the days till the failure of an equipment.
- **Humidity**, and
- **Temperature** also affect the longetivity of an equipment.
