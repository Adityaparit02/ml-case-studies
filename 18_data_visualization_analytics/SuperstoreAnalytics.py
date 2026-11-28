###############################################################################################
#
#   Case Study    : Data Visualization and Analytics
#   Description   : Exploratory Data Analysis, statistical analysis, a one-page dashboard and
#                   an HTML report on real-world retail sales data.
#   Dataset       : superstore.csv  (Global Superstore sample - 1,000 orders, 24 columns)
#   Output        : Output/  - individual charts, dashboard.png and report.html
#   Author        : Aditya Namdeo Parit
#   Date          : 28/11/26
#
###############################################################################################

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

Border = "-" * 70
OUTPUT_FOLDER = "Output"
sns.set_theme(style="whitegrid")


######################## Step 1 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : LoadData
# Description   : Loads the superstore csv and converts date columns into datetime
# Input         : Name of csv file
# Output        : Data Frame
#----------------------------------------------------------------------------------------------
def LoadData(FileName):
    df = pd.read_csv(FileName, encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")

    print(Border)
    print("Step 1 : Dataset Loaded Successfully")
    print("Shape of dataset : ", df.shape)
    print(df[["Order Date", "Category", "Market", "Sales", "Profit"]].head())

    return df


######################## Step 2 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : CleanData
# Description   : Checks data quality and creates new analysis columns
# Input         : Data Frame
# Output        : Cleaned Data Frame
#----------------------------------------------------------------------------------------------
def CleanData(df):
    print(Border)
    print("Step 2 : Data Cleaning and Feature Creation")
    Missing = df.isnull().sum()
    print("Columns with missing values : ", {k: int(v) for k, v in Missing[Missing > 0].items()})
    print("Duplicate rows : ", int(df.duplicated().sum()))

    # Postal Code is missing for non-US orders - it is not needed for analysis
    df = df.drop(columns=["Postal Code"])

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
    df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Profit Margin %"] = (df["Profit"] / df["Sales"] * 100).round(2)
    df["Loss Making"] = df["Profit"] < 0

    return df


######################## Step 3 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : KeyMetrics
# Description   : Calculates business KPIs
# Input         : Data Frame
# Output        : Dictionary of KPIs
#----------------------------------------------------------------------------------------------
def KeyMetrics(df):
    KPI = {
        "Total Sales": round(df["Sales"].sum(), 2),
        "Total Profit": round(df["Profit"].sum(), 2),
        "Overall Margin %": round(df["Profit"].sum() / df["Sales"].sum() * 100, 2),
        "Orders": df["Order ID"].nunique(),
        "Customers": df["Customer ID"].nunique(),
        "Loss Making Orders %": round(df["Loss Making"].mean() * 100, 2),
        "Average Shipping Days": round(df["Shipping Days"].mean(), 2),
    }

    print(Border)
    print("Step 3 : Key Business Metrics")
    for Key, Value in KPI.items():
        print("   %-25s : %s" % (Key, Value))
    return KPI


######################## Step 4 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : StatisticalAnalysis
# Description   : Answers business questions with statistics
#                 Q1 : Does a higher discount reduce profit?        (Pearson correlation)
#                 Q2 : Is profit different between categories?      (One-way ANOVA)
#                 Q3 : Does ship mode change shipping time?         (group means)
# Input         : Data Frame
# Output        : List of findings (text)
#----------------------------------------------------------------------------------------------
def StatisticalAnalysis(df):
    print(Border)
    print("Step 4 : Statistical Analysis")
    Findings = []

    r, p = stats.pearsonr(df["Discount"], df["Profit Margin %"])
    Text = "Discount vs profit margin : correlation r = %.2f (p = %.3g). %s" % (
        r, p, "Higher discounts clearly reduce margin." if (r < 0 and p < 0.05) else "No significant link.")
    Findings.append(Text)

    Groups = [g["Profit"].values for _, g in df.groupby("Category")]
    F, p = stats.f_oneway(*Groups)
    Text = "Profit by category (ANOVA) : F = %.2f, p = %.3g. %s" % (
        F, p, "Categories differ significantly." if p < 0.05 else "No significant difference between categories.")
    Findings.append(Text)

    ShipMeans = df.groupby("Ship Mode")["Shipping Days"].mean().sort_values()
    Findings.append("Average shipping days by mode : " +
                    ", ".join("%s %.1f" % (k, v) for k, v in ShipMeans.items()))

    for Line in Findings:
        print("   - " + Line)
    return Findings


######################## Step 5 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : CreateCharts
# Description   : Creates individual charts and a 6-panel dashboard image
# Input         : Data Frame , KPI dictionary
# Output        : List of chart file names
#----------------------------------------------------------------------------------------------
def CreateCharts(df, KPI):
    print(Border)
    print("Step 5 : Creating charts and dashboard")

    Fig, Axes = plt.subplots(3, 2, figsize=(16, 15))
    Fig.suptitle("Global Superstore - Sales Dashboard\nSales %s | Profit %s | Margin %s %% | Orders %s"
                 % (f"{KPI['Total Sales']:,.0f}", f"{KPI['Total Profit']:,.0f}",
                    KPI["Overall Margin %"], KPI["Orders"]), fontsize=16, fontweight="bold")

    # 1. Sales and profit by category
    ByCategory = df.groupby("Category")[["Sales", "Profit"]].sum()
    ByCategory.plot(kind="bar", ax=Axes[0, 0], rot=0)
    Axes[0, 0].set_title("Sales and Profit by Category")

    # 2. Profit by sub-category (shows which products lose money)
    BySub = df.groupby("Sub-Category")["Profit"].sum().sort_values()
    BySub.plot(kind="barh", ax=Axes[0, 1], color=["red" if v < 0 else "green" for v in BySub])
    Axes[0, 1].set_title("Profit by Sub-Category (red = loss)")

    # 3. Sales by market
    df.groupby("Market")["Sales"].sum().sort_values(ascending=False).plot(kind="bar", ax=Axes[1, 0], rot=0, color="steelblue")
    Axes[1, 0].set_title("Sales by Market")

    # 4. Monthly sales trend
    Monthly = df.groupby(df["Order Date"].dt.to_period("Q"))["Sales"].sum()
    Monthly.index = Monthly.index.astype(str)
    Monthly.plot(ax=Axes[1, 1], marker="o")
    Axes[1, 1].set_title("Quarterly Sales Trend")
    Axes[1, 1].tick_params(axis="x", rotation=45)

    # 5. Discount vs profit margin
    sns.scatterplot(data=df, x="Discount", y="Profit Margin %", hue="Category", alpha=0.6, ax=Axes[2, 0])
    Axes[2, 0].set_title("Discount vs Profit Margin")

    # 6. Customer segment share
    df.groupby("Segment")["Sales"].sum().plot(kind="pie", autopct="%1.1f%%", ax=Axes[2, 1])
    Axes[2, 1].set_ylabel("")
    Axes[2, 1].set_title("Sales Share by Customer Segment")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_FOLDER, "dashboard.png"), dpi=110)
    plt.close()

    # Extra individual charts
    Files = ["dashboard.png"]

    plt.figure(figsize=(7, 5))
    sns.heatmap(df[["Sales", "Quantity", "Discount", "Profit", "Shipping Cost", "Shipping Days"]].corr(),
                annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "correlation_heatmap.png"))
    plt.close()
    Files.append("correlation_heatmap.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Order Priority", y="Shipping Days",
                order=["Critical", "High", "Medium", "Low"])
    plt.title("Shipping Days by Order Priority")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "shipping_by_priority.png"))
    plt.close()
    Files.append("shipping_by_priority.png")

    print("Charts saved : ", Files)
    return Files


######################## Step 6 ###############################################################
#----------------------------------------------------------------------------------------------
# Function Name : GenerateReport
# Description   : Writes an HTML report with KPIs, findings, top tables and all charts.
#                 Open Output/report.html in any browser.
# Input         : Data Frame , KPIs , findings , chart files
# Output        : None
#----------------------------------------------------------------------------------------------
def GenerateReport(df, KPI, Findings, Charts):
    TopProducts = (df.groupby("Product Name")["Sales"].sum().sort_values(ascending=False)
                   .head(10).round(2).reset_index())
    LossProducts = (df.groupby("Product Name")["Profit"].sum().sort_values()
                    .head(10).round(2).reset_index())

    KpiCards = "".join('<div class="card"><b>%s</b><br>%s</div>' % (k, f"{v:,}" if isinstance(v, (int, float)) else v)
                       for k, v in KPI.items())
    FindingList = "".join("<li>%s</li>" % f for f in Findings)
    Images = "".join('<img src="%s">' % c for c in Charts)

    Html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Superstore Analytics Report</title>
<style>body{{font-family:Arial;margin:30px;color:#222}} .card{{display:inline-block;padding:12px 18px;margin:6px;
background:#eef3fb;border-radius:8px;min-width:150px}} img{{max-width:100%;margin:12px 0;border:1px solid #ddd}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px 8px}} th{{background:#f2f2f2}}</style></head><body>
<h1>Global Superstore - Analytics Report</h1>
<p>Orders from {df['Order Date'].min():%d %b %Y} to {df['Order Date'].max():%d %b %Y}</p>
<h2>Key Metrics</h2>{KpiCards}
<h2>Statistical Findings</h2><ul>{FindingList}</ul>
<h2>Top 10 Products by Sales</h2>{TopProducts.to_html(index=False)}
<h2>10 Most Loss-Making Products</h2>{LossProducts.to_html(index=False)}
<h2>Charts</h2>{Images}
</body></html>"""

    with open(os.path.join(OUTPUT_FOLDER, "report.html"), "w", encoding="utf-8") as File:
        File.write(Html)

    print(Border)
    print("Step 6 : HTML report created : ", os.path.join(OUTPUT_FOLDER, "report.html"))


#----------------------------------------------------------------------------------------------
# Function Name : main
# Description   : Entry point function
#----------------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    df = LoadData("superstore.csv")                                     # Step 1
    df = CleanData(df)                                                  # Step 2
    KPI = KeyMetrics(df)                                                # Step 3
    Findings = StatisticalAnalysis(df)                                  # Step 4
    Charts = CreateCharts(df, KPI)                                      # Step 5
    GenerateReport(df, KPI, Findings, Charts)                           # Step 6


if __name__ == "__main__":
    main()
