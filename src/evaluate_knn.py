import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from feature_extraction import ROOT,LABELS,extract

def main():
    saved=joblib.load(ROOT/'models'/'knn.joblib')
    test=extract('test')
    pred=saved['model'].predict(test[saved['features']].to_numpy())
    report=f"Test accuracy: {accuracy_score(test.ClassID,pred):.2%}\n"+classification_report(test.ClassID,pred,labels=list(range(5)),target_names=LABELS,zero_division=0)
    print(report)
    (ROOT/'results'/'test_report.txt').write_text(report)
    test.assign(PredictedClass=pred,PredictedLabel=[LABELS[i] for i in pred]).to_csv(ROOT/'results'/'test_predictions.csv',index=False)
    ConfusionMatrixDisplay.from_predictions(test.ClassID,pred,labels=list(range(5)),display_labels=LABELS,xticks_rotation=30,cmap='Blues')
    plt.tight_layout(); plt.savefig(ROOT/'results'/'confusion_matrix.png',dpi=180); plt.close()

if __name__=='__main__': main()
