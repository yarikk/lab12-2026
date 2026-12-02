import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Встановлюю гарний візуальний стиль для графіків
sns.set_theme(style="whitegrid")

# Завантаження даних
print("Завантаження датасету Wine Quality (ID: 186)...")
wine_quality = fetch_ucirepo(id=186)

# Отримую повну таблицю
df = wine_quality.data.original

# Аналіз даних
print("\n--- Назви всіх 13 стовпців ---")
print(df.columns.tolist())

print("\n--- Метадані ---")
print(wine_quality.metadata['abstract'])

print("\n--- Інформація про змінні ---")
print(wine_quality.variables[['name', 'role', 'type', 'missing_values']])

print("\n--- Перші 5 рядків таблиці ---")
print(df.head())

print("\n--- Основна статистика ---")
print(df.describe())

# Побудова та збереження графіків
print("\nПочинаємо побудову графіків...")

# Гістограма (Histogram) - показує розподіл вмісту алкоголю
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='alcohol', hue='color', bins=30, kde=True, palette='Set1')
plt.title('Розподіл вмісту алкоголю у червоному та білому вині', fontsize=14)
plt.xlabel('Вміст алкоголю (% об.)', fontsize=12)
plt.ylabel('Кількість зразків', fontsize=12)
plt.tight_layout()
plt.savefig('histogram_alcohol.png', dpi=300)
plt.close()

# Діаграма розсіювання (Scatter plot) - залежність щільності від цукру
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='residual_sugar', y='density', hue='color', alpha=0.6, palette='Set1')
plt.xlim(0, 25) # Обмежую вісь X для кращої видимості основної маси даних
plt.ylim(0.985, 1.005)
plt.title('Залежність щільності вина від вмісту залишкового цукру', fontsize=14)
plt.xlabel('Залишковий цукор (г/дм³)', fontsize=12)
plt.ylabel('Щільність (г/см³)', fontsize=12)
plt.legend(title='Тип вина')
plt.tight_layout()
plt.savefig('scatterplot_sugar_density.png', dpi=300)
plt.close()

# Стовпчикова діаграма (Bar plot) - середній алкоголь для кожної оцінки якості
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='quality', y='alcohol', hue='color', palette='viridis')
plt.title('Середній вміст алкоголю залежно від оцінки якості вина', fontsize=14)
plt.xlabel('Оцінка якості (бали від 0 до 10)', fontsize=12)
plt.ylabel('Середній вміст алкоголю (% об.)', fontsize=12)
plt.ylim(8, 13)
plt.legend(title='Тип вина')
plt.tight_layout()
plt.savefig('barplot_quality_alcohol.png', dpi=300)
plt.close()

# Ящик з вусами (Box plot) - розподіл леткої кислотності та викиди
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='quality', y='volatile_acidity', hue='quality', palette='Set2', legend=False)
plt.title('Розподіл леткої кислотності за оцінками якості', fontsize=14)
plt.xlabel('Оцінка якості (бали від 0 до 10)', fontsize=12)
plt.ylabel('Летка кислотність (г/дм³)', fontsize=12)
plt.tight_layout()
plt.savefig('boxplot_volatile_acidity.png', dpi=300)
plt.close()

# Теплова карта кореляцій (Heatmap) - зв'язки між усіма числовими змінними
plt.figure(figsize=(12, 9))
numeric_df = df.select_dtypes(include=['number'])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Матриця кореляцій фізико-хімічних показників вина', fontsize=14)
plt.tight_layout()
plt.savefig('heatmap_correlations.png', dpi=300)
plt.close()

print("Готовo. Усі 5 графіків збережено у кореневу папку репозиторію.")