import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

df = pd.read_csv("data/clinic_appointments.csv")
df["no_show"] = (df["no_show"] == "no-show").astype(int)
features = ["lead_time_days", "prior_no_shows", "age", "distance_miles",
            "sms_reminder", "new_patient", "appointment_hour"]
X, y = df[features], df["no_show"]
print(len(df), "appointments,", y.sum(), "no-shows (", round(y.mean() * 100, 1), "% )")

# 70/30 split, keeping the no-show rate the same in both parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(len(X_train), "train,", len(X_test), "test")
print("no-show rate: train", round(y_train.mean(), 3), "test", round(y_test.mean(), 3))

# v1: depth 3 so the clinic manager can read the rules
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=features))

# baseline = most common class: everyone shows (hold every slot)
base_pred = [0] * len(y_test)
v1_pred = list(tree.predict(X_test))

# cost table (from the assignment)
def value(pred, actual):
    total = 0
    for p, a in zip(pred, actual):
        if p == 1 and a == 0:
            total -= 60    # overbooked, both came
        elif p == 0 and a == 1:
            total -= 120   # held, slot sat empty
    return total

for name, pred in [("baseline", base_pred), ("v1", v1_pred)]:
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    total = value(pred, y_test)
    print(f"{name}: TN={tn} FP={fp} FN={fn} TP={tp} | accuracy {accuracy_score(y_test, pred):.3f} "
          f"precision {precision_score(y_test, pred, zero_division=0):.3f} recall {recall_score(y_test, pred):.3f} "
          f"| value ${total} total, ${total / len(y_test):.2f} per appointment")
print(f"v1 training accuracy {tree.score(X_train, y_train):.3f} vs test accuracy {tree.score(X_test, y_test):.3f}")

# decision rule
def overbook_or_hold(appt):
    row = pd.DataFrame([appt])[features]
    return "overbook" if tree.predict(row)[0] == 1 else "hold", int(tree.apply(row)[0])

D = {"lead_time_days": 21, "prior_no_shows": 1, "age": 27, "distance_miles": 9.5,
     "sms_reminder": 0, "new_patient": 1, "appointment_hour": 15}
E = {"lead_time_days": 3, "prior_no_shows": 0, "age": 61, "distance_miles": 2.0,
     "sms_reminder": 1, "new_patient": 0, "appointment_hour": 9}
for name, appt in [("D", D), ("E", E)]:
    decision, leaf = overbook_or_hold(appt)
    counts = tree.tree_.value[leaf][0] * tree.tree_.n_node_samples[leaf]
    print(f"{name}: leaf {leaf} (train: {counts[0]:.0f} showed, {counts[1]:.0f} no-shows) -> {decision}")

# per year (ASSUMPTION: 40 appointments a day, 250 days = 10,000 a year)
YEARLY = 10_000
for name, pred in [("baseline", base_pred), ("v1", v1_pred)]:
    per = value(pred, y_test) / len(y_test)
    print(f"{name}: ${per * YEARLY:,.0f} per year at {YEARLY:,} appointments")

plt.figure(figsize=(14, 7))
plot_tree(tree, feature_names=features, class_names=["show", "no-show"], filled=True, fontsize=8, node_ids=True)
plt.savefig("tree.png", dpi=150, bbox_inches="tight")
