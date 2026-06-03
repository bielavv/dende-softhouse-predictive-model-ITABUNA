import os
import pickle
import pandas as pd
from src.preprocessamento import *
from src.treinamento import *
from src.avaliacao import *

os.makedirs('resultados', exist_ok=True)
os.makedirs('modelos', exist_ok=True)

def main():
    print("="*60)
    print(" MODELO PREDITIVO - COPA DO MUNDO 2026")
    print("="*60)
    
    print("\n[1] Carregando dados...")
    train_df, test_df = carregar_dados('dados/train.csv', 'dados/test.csv')
    print(f"Treino: {train_df.shape} | Teste: {test_df.shape}")
    
    X, y = separar_features_target(train_df)
    X_test = preparar_teste(test_df)
    print(f"Features: {X.shape[1]}")
    
    print("\n[2] Codificando variáveis categóricas...")
    X, X_test, encoders = codificar_categorias(X, X_test)
    
    print("\n[3] Padronizando dados numéricos...")
    X_scaled, X_test_scaled, scaler = padronizar_dados(X, X_test)
    
    print("\n[4] Dividindo dados...")
    X_train, X_val, y_train, y_val = dividir_dados(X_scaled, y)
    
    print("\n[5] Treinando modelos...")
    
    print("\n--- Regressão Logística ---")
    lr_grid = treinar_regressao_logistica(X_train, y_train)
    resultados_lr = avaliar_modelo(lr_grid.best_estimator_, X_val, y_val, "Regressão Logística")
    
    print("\n--- Random Forest ---")
    rf_grid = treinar_random_forest(X_train, y_train)
    resultados_rf = avaliar_modelo(rf_grid.best_estimator_, X_val, y_val, "Random Forest")
    
    print("\n--- SVM ---")
    svm_grid = treinar_svm(X_train, y_train)
    resultados_svm = avaliar_modelo(svm_grid.best_estimator_, X_val, y_val, "SVM")
    
    print("\n[6] Comparando resultados...")
    df_resultados, melhor = comparar_modelos([
        resultados_lr, resultados_rf, resultados_svm
    ])
    
    print(f"\nMelhor modelo: {melhor['modelo']}")
    print(f"F1-Score: {melhor['f1_score']:.4f}")
    print(f"Acurácia: {melhor['acurácia']:.4f}")
    
    if melhor['modelo'] == 'Regressão Logística':
        melhor_estimator = lr_grid.best_estimator_
    elif melhor['modelo'] == 'Random Forest':
        melhor_estimator = rf_grid.best_estimator_
    else:
        melhor_estimator = svm_grid.best_estimator_
    
    plotar_matriz_confusao(y_val, melhor['predicoes'], melhor['modelo'], 
                          'resultados/matriz_confusao.png')
    
    print("\n[7] Gerando predições para teste...")
    probabilidades = melhor_estimator.predict_proba(X_test_scaled)
    predicoes = melhor_estimator.predict(X_test_scaled)
    
    resultado_final = pd.DataFrame({
        'team_name': test_df['team_name'],
        'probabilidade_campeao': probabilidades[:, 1],
        'predicao': predicoes,
        'predicao_label': np.where(predicoes == 1, 'Campeão', 'Não Campeão')
    }).sort_values('probabilidade_campeao', ascending=False)
    
    resultado_final.to_csv('resultados/predicoes_copa_2026.csv', index=False)
    print("Predições salvas em 'resultados/predicoes_copa_2026.csv'")
    
    with open('modelos/melhor_modelo_copa2026.pkl', 'wb') as f:
        pickle.dump({
            'modelo': melhor_estimator,
            'scaler': scaler,
            'label_encoders': encoders
        }, f)
    print("Modelo salvo em 'modelos/melhor_modelo_copa2026.pkl'")

    df_predicoes = pd.read_csv('resultados/predicoes_copa_2026.csv')

    ranking_pais = df_predicoes.groupby('team_name')['probabilidade_campeao'].agg(['mean', 'max', 'min']).round(4)
    ranking_pais.columns = ['prob_media', 'prob_max', 'prob_min']
    ranking_pais = ranking_pais.sort_values('prob_media', ascending=False)

    print("\n🏆 TOP 10 FAVORITOS (MÉDIA DAS PROBABILIDADES):")
    print(ranking_pais.head(10).to_string())

    print("\n" + "="*60)
    print(" PROCESSO CONCLUÍDO!")
    print("="*60)

if __name__ == "__main__":
    main()