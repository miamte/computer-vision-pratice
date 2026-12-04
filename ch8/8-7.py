"""견종 분류 모델 학습 및 class_names 저장 — 8-8 실습용."""
import argparse,json
from pathlib import Path
def main():
    import tensorflow as tf
    from tensorflow.keras.applications import DenseNet121
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--epochs",type=int,default=5);p.add_argument("--output",default="dog_model.keras");p.add_argument("--labels",default="class_names.json");a=p.parse_args()
    kw=dict(validation_split=.2,seed=123,image_size=(224,224),batch_size=16)
    train=tf.keras.utils.image_dataset_from_directory(a.dataset,subset="training",**kw)
    val=tf.keras.utils.image_dataset_from_directory(a.dataset,subset="validation",**kw)
    labels=train.class_names
    Path(a.labels).write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding="utf-8")
    base=DenseNet121(weights="imagenet",include_top=False,input_shape=(224,224,3));base.trainable=False
    model=tf.keras.Sequential([tf.keras.layers.Input(shape=(224,224,3)),tf.keras.layers.Rescaling(1/255),base,tf.keras.layers.GlobalAveragePooling2D(),tf.keras.layers.Dense(1024,activation="relu"),tf.keras.layers.Dropout(.5),tf.keras.layers.Dense(len(labels),activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    model.fit(train,validation_data=val,epochs=a.epochs)
    print("검증 정확도:",model.evaluate(val)[1]);model.save(a.output)
if __name__=="__main__":main()
