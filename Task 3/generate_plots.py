import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px


OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def load_and_clean():
    df = sns.load_dataset("tips")
    # basic cleaning
    df = df.dropna().copy()
    df['day'] = df['day'].astype('category')
    df['time'] = df['time'].astype('category')
    return df


def save_fig(fig, name, dpi=150):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print(f"Saved: {path}")


def create_visualizations(df):
    # 1. Bar plot: average total_bill by day
    fig, ax = plt.subplots(figsize=(6,4))
    sns.barplot(data=df, x='day', y='total_bill', estimator='mean', ax=ax, ci=None, palette='muted')
    ax.set_title('Average Total Bill by Day')
    ax.set_ylabel('Average total bill ($)')
    save_fig(fig, 'avg_total_bill_by_day.png')

    # 2. Boxplot: tip distribution by day and smoker
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(data=df, x='day', y='tip', hue='smoker', ax=ax, palette='Set2')
    ax.set_title('Tip Distribution by Day and Smoker')
    save_fig(fig, 'tip_boxplot_by_day_smoker.png')

    # 3. Scatter + regression: total_bill vs tip
    fig, ax = plt.subplots(figsize=(6,5))
    sns.regplot(data=df, x='total_bill', y='tip', scatter_kws={'alpha':0.6})
    ax.set_title('Tip vs Total Bill (with regression)')
    save_fig(fig, 'tip_vs_totalbill_regression.png')

    # 4. Heatmap of correlations
    corr = df.select_dtypes(include='number').corr()
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(corr, annot=True, cmap='vlag', center=0, ax=ax)
    ax.set_title('Correlation matrix (numeric features)')
    save_fig(fig, 'correlation_heatmap.png')

    # 5. Pairplot (small sample for speed)
    sample = df.sample(min(200, len(df)), random_state=1)
    pp = sns.pairplot(sample, vars=['total_bill', 'tip', 'size'], hue='time', corner=True)
    pp.savefig(os.path.join(OUT_DIR, 'pairplot.png'))
    plt.close('all')
    print(f"Saved: {os.path.join(OUT_DIR, 'pairplot.png')}")

    # 6. Interactive Plotly scatter
    fig = px.scatter(df, x='total_bill', y='tip', color='day', symbol='smoker',
                     size='size', hover_data=['sex', 'time'], title='Interactive: Tip vs Total Bill')
    html_path = os.path.join(OUT_DIR, 'interactive_tip_vs_totalbill.html')
    fig.write_html(html_path, include_plotlyjs='cdn')
    print(f"Saved: {html_path}")


def export_summary(df):
    summary = df.groupby(['day', 'time']).agg(
        count=('total_bill','size'),
        avg_total=('total_bill','mean'),
        avg_tip=('tip','mean')
    ).reset_index()
    path = os.path.join(OUT_DIR, 'summary_by_day_time.csv')
    summary.to_csv(path, index=False)
    print(f"Saved: {path}")


def main():
    df = load_and_clean()
    create_visualizations(df)
    export_summary(df)


if __name__ == '__main__':
    main()
