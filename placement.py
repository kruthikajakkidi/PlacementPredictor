

# Dataset file
file_name = '/content/Placement_Prediction_Dataset_2020_2025_Separate_Sheets.xlsx'

# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load all sheets and combine them
xls = pd.ExcelFile(file_name)
df_list = []

for sheet in xls.sheet_names:
    df_list.append(pd.read_excel(xls, sheet_name=sheet))

df = pd.concat(df_list, ignore_index=True)

print("Dataset Shape:", df.shape)
df.head()

# Encode categorical columns
le_branch = LabelEncoder()
le_gender = LabelEncoder()

df["branch"] = le_branch.fit_transform(df["branch"])
df["gender"] = le_gender.fit_transform(df["gender"])

# Features and target
X = df.drop(["student_id", "placement_status (0=No,1=Yes)", "salary_package_lpa"], axis=1)
y = df["placement_status (0=No,1=Yes)"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)



import ipywidgets as widgets
from IPython.display import display

year_input = widgets.Dropdown(
    options=[2020, 2021, 2022, 2023, 2024, 2025],
    description='Year:'
)

branch_input = widgets.Dropdown(
    options=list(le_branch.classes_),
    description='Branch:'
)

gender_input = widgets.Dropdown(
    options=list(le_gender.classes_),
    description='Gender:'
)

cgpa_input = widgets.FloatSlider(
    value=7.0, min=5.0, max=10.0, step=0.1, description='CGPA:'
)

tenth_input = widgets.IntSlider(
    value=75, min=50, max=100, step=1, description='10th %:'
)

twelfth_input = widgets.IntSlider(
    value=75, min=50, max=100, step=1, description='12th %:'
)

backlogs_input = widgets.IntSlider(
    value=0, min=0, max=5, step=1, description='Backlogs:'
)

internships_input = widgets.IntSlider(
    value=1, min=0, max=5, step=1, description='Internships:'
)

projects_input = widgets.IntSlider(
    value=2, min=0, max=10, step=1, description='Projects:'
)

dsa_input = widgets.IntSlider(
    value=3, min=1, max=5, step=1, description='DSA Rating:'
)

communication_input = widgets.IntSlider(
    value=3, min=1, max=5, step=1, description='Communication:'
)

certifications_input = widgets.IntSlider(
    value=1, min=0, max=10, step=1, description='Certifications:'
)

hackathons_input = widgets.IntSlider(
    value=0, min=0, max=10, step=1, description='Hackathons:'
)

button = widgets.Button(description="Predict Placement")
output = widgets.Output()

# Prediction when button is clicked
def on_button_clicked(b):
    with output:
        output.clear_output()

        branch_encoded = le_branch.transform([branch_input.value])[0]
        gender_encoded = le_gender.transform([gender_input.value])[0]

        sample = np.array([[year_input.value,
                            branch_encoded,
                            gender_encoded,
                            cgpa_input.value,
                            tenth_input.value,
                            twelfth_input.value,
                            backlogs_input.value,
                            internships_input.value,
                            projects_input.value,
                            dsa_input.value,
                            communication_input.value,
                            certifications_input.value,
                            hackathons_input.value]])

        prediction = model.predict(sample)
        probability = model.predict_proba(sample)

        if prediction[0] == 1:
            print("Prediction: Placed")
        else:
            print("Prediction: Not Placed")

        print("Placement Probability:", round(probability[0][1]*100, 2), "%")
        print("Model Accuracy:", round(accuracy*100, 2), "%")

button.on_click(on_button_clicked)

# Display widgets
display(year_input, branch_input, gender_input,
        cgpa_input, tenth_input, twelfth_input,
        backlogs_input, internships_input, projects_input,
        dsa_input, communication_input,
        certifications_input, hackathons_input,
        button, output)


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print("\nModel Accuracy:", round(accuracy*100,2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

plt.figure()
sns.heatmap(cm, annot=True)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature importance
importances = model.feature_importances_
features = X.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure()
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.title("Feature Importance")
plt.gca().invert_yaxis()
plt.show()



print("\n--- Sample Student Prediction ---")

sample = np.array([[2025, 0, 1, 8.2, 90, 88, 0, 2, 4, 4, 4, 2, 1]])

prediction = model.predict(sample)
prob = model.predict_proba(sample)

print("Prediction:", "Placed" if prediction[0]==1 else "Not Placed")
print("Probability:", round(prob[0][1]*100,2), "%")