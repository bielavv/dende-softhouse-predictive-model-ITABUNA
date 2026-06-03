import pandas as pd
import os

caminho_base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print(f" Caminho base: {caminho_base}")

train_path = os.path.join(caminho_base, 'dados', 'train.csv')
test_path = os.path.join(caminho_base, 'dados', 'test.csv')

print(f" Train: {train_path}")
print(f" Test: {test_path}")

if not os.path.exists(train_path):
    print(f" ERRO: Arquivo não encontrado em {train_path}")
    exit(1)

if not os.path.exists(test_path):
    print(f" ERRO: Arquivo não encontrado em {test_path}")
    exit(1)

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("\n" + "="*60)
print(" ANÁLISE RÁPIDA DE DADOS")
print("="*60)

print("\n VALORES AUSENTES:")

for nome, df in [("TREINO", train_df), ("TESTE", test_df)]:
    total_ausentes = df.isnull().sum().sum()
    print(f"\n  {nome}:")
    print(f"    • Total: {total_ausentes} valores ausentes")
    
    if total_ausentes > 0:
        colunas_com_ausentes = df.columns[df.isnull().any()].tolist()
        for col in colunas_com_ausentes:
            qtd = df[col].isnull().sum()
            pct = (qtd / len(df)) * 100
            print(f"    • {col}: {qtd} ausentes ({pct:.1f}%)")
    else:
        print(f"    Nenhum valor ausente!")

print("\n\n REGISTROS DUPLICADOS:")

for nome, df in [("TREINO", train_df), ("TESTE", test_df)]:
    duplicatas = df.duplicated().sum()
    pct = (duplicatas / len(df)) * 100
    print(f"  {nome}: {duplicatas} registros duplicados ({pct:.2f}%)")
print("\n" + "="*60)
print(" RESUMO FINAL")
print("="*60)

resumo = pd.DataFrame({
    'Dataset': ['TREINO', 'TESTE'],
    'Linhas': [len(train_df), len(test_df)],
    'Colunas': [train_df.shape[1], test_df.shape[1]],
    'Valores Ausentes': [train_df.isnull().sum().sum(), test_df.isnull().sum().sum()],
    'Duplicados': [train_df.duplicated().sum(), test_df.duplicated().sum()]
})
print(resumo.to_string(index=False))

print("\n Análise concluída!")