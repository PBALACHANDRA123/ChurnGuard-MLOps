from sklearn.linear_model import LogisticRegression
model=LogisticRegression().fit([[1,0],[2,1],[3,0],[8,5],[9,6],[10,8]],[0,0,0,1,1,1])
def run(data):
    x=[float(data['months']),float(data['complaints'])]
    if not all(0<=v<=1000 for v in x): raise ValueError('Out of range')
    return {'probability':float(model.predict_proba([x])[0,1]),'demo_model':True}
