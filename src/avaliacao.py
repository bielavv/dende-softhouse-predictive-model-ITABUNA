import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def avaliar_modelo(modelo, X_val, y_val, nome_modelo):
    y_pred = modelo.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    print(f"\n{nome_modelo}")
    print(f"  Acurácia: {acc:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    
    return {'modelo': nome_modelo, 'acurácia': acc, 'f1_score': f1, 'predicoes': y_pred}

def comparar_modelos(resultados_lista):
    df = pd.DataFrame(resultados_lista)
    melhor = df.loc[df['f1_score'].idxmax()]
    return df, melhor

def plotar_matriz_confusao(y_true, y_pred, nome_modelo, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Não Campeão', 'Campeão'],
                yticklabels=['Não Campeão', 'Campeão'])
    plt.title(f'Matriz de Confusão - {nome_modelo}')
    plt.ylabel('Real')
    plt.xlabel('Predito')
    if save_path:
        plt.savefig(save_path)
    plt.close()