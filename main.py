import string
import time
from PIL import Image # type: ignore
import pandas as pd # type: ignore
import numpy as np # type: ignore
import tensorflow  as tf # type: ignore
import matplotlib.pyplot as plt # type: ignore
import os
from pickle import dump,load
from keras.applications.xception import Xception,preprocess_input # type: ignore
from keras.preprocessing.image import load_img,img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences #because the captions have different length so we need this
from keras.utils import to_categorical,get_file
from keras.layers import add
from keras.models import Model,load_model
from keras.layers import Input , Dense, LSTM , Embedding , Dropout

from tqdm import tqdm

def load_doc(filename):
    file=open(filename,'r')
    text=file.read()
    file.close()
    return text

def all_img_captions(filename):
    file=load_doc(filename)
    captions=file.split('\n')
    descriptions={}
    for caption in captions[:-1]:
        img,caption=caption.split('\t')
        if img[:-2]  not in descriptions:
            descriptions[img[:-2]]=[caption]
        else:
            descriptions[img[:-2]].append(caption)
    return descriptions

#Data Cleaning
#1.lowercase
#2.Remove punctuations
#3.Remove numbers

def cleaning_text(captions):
    table=str.maketrans('','',string.punctuation)
    for img,caps in captions.items():
        for i ,img_caption in enumerate(caps):
            img_caption.replace('-','')
            desc=img_caption.split()
            desc=[word.lower() for word in desc] # Lowercase
            desc=[word.translate(table) for word in desc] # Remove Punctuation
            desc=[word for word in desc if (len(word))>1] # the 1 len words removal
            desc=[word for word in desc if (word.isalpha())] # Removing numbers

            img_caption=" ".join(desc)
            captions[img][i]=img_caption
    return captions

def text_vocublary(descriptions):
    vocab=set()
    for keys in descriptions.keys():
        [vocab.update(d.split()) for d in descriptions[keys]]
    return vocab

def save_descriptions(descriptions,filename):
    lines=[]
    for key ,desc_list in descriptions.items():
        for desc in desc_list:
            lines.append(key+'\t'+desc)
    data="\n".join(lines)
    file=open(filename,'w')
    file.write(data)
    file.close()

dataset_text="/Users/yuvrajsinghshekhawat/Image_captioning_generator/Flickr8k_text"
dataset_img="/Users/yuvrajsinghshekhawat/Image_captioning_generator/Flicker8k_Dataset"


filename=dataset_text+"/Flickr8k.token.txt"
descriptions=all_img_captions(filename)
print("len of descriptions:", len(descriptions))

clean_descriptions=cleaning_text(descriptions)
vocabulary=text_vocublary(clean_descriptions)
print("len of the vocabulary:",len(vocabulary))


save_descriptions(clean_descriptions,"descriptions.txt")

# Downloading the model

def download_with_retries(url,filename,max_retries=3):
    for attempt in range(max_retries):
        try:
            get_file(filename,url)
        except Exception as e:
            if attempt==max_retries-1:
                raise e
            print(f"Download attempt Failed")
            time.sleep(3)


weights_url = "https://storage.googleapis.com/tensorflow/keras-applications/xception/xception_weights_tf_dim_ordering_tf_kernels_notop.h5"
weights_path = download_with_retries(weights_url, 'xception_weights.h5')
model=Xception(include_top=False,pooling="avg",weights=weights_path) # False means we do not want the last dense layer which is for classify the images so we did include top =False
#Pooling is avg because we want that the new layer create at last is made same size as the previous layers
    
# Extracting the Features

def extract_features(directory):
    features={}
    valid_images=['.jpg','jpeg','.png']
    for img in tqdm (os.listdir(directory)): # type: ignore
        ext=os.path.splitext(img)[1].lower()
        if ext not in valid_images:
            continue
        filename=directory+"/"+img
        image=Image.open(filename)
        image=image.resize((299,299))# beacuse the xception model accept this rang of height
        image=np.expand_dims(image,axis=0)
        image=image/127.5
        image=image-1.0

        feature=model.predict(image)
        features[img]=feature
    return features

features=extract_features(dataset_img)
#dump(features,open("features.p","wb"))

features=load(open("features.p","rb"))

def load_photos(filename):
    file=load_doc(filename)
    photos=file.split("\n")[:-1]
    photos_present=[photo for photo in photos if os.path.exists(os.path.join(dataset_img,photo))]
    return photos_present


def load_clean_descriptions(filename,photos):
    file=load_doc(filename)
    descriptions={}
    for line in file.split("\n"):
        word=line.split()
        if len(word)<1:
            continue
        image,image_captions=word[0],word[1:]
        if image in photos:
            if image not in descriptions:
                descriptions[image]=[]
            desc='<start>'+" ".join(image_captions)+'<end>'
            descriptions[image].append(desc)
    return descriptions

def load_features(photos):
    all_features=load(open("features.p","rb"))
    features={k:all_features[k] for k in photos}
    return features

filename="/Users/yuvrajsinghshekhawat/Image_captioning_generator/Flickr8k_text/Flickr_8k.trainImages.txt"
train_img=load_photos(filename)
train_descriptions=load_clean_descriptions("descriptions.txt",train_img)
train_features=load_features(train_img)

def dict_to_list(descriptions):
    all_desc=[]
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]
    return all_desc

def create_tokenizer(descrioptions):
    all_desc=dict_to_list(descriptions)
    tokenizer=Tokenizer()
    tokenizer.fit_on_texts(all_desc)
    return tokenizer

tokenizer=create_tokenizer(train_descriptions)

#dump(tokenizer,open("tokenizer.p","wb"))

vocab_size=len(tokenizer.word_index)+1
print(vocab_size)   

def max_length(descriptions):
    desc_list=dict_to_list(descriptions)
    return max(len(d.split())for d in desc_list)

max_length=max_length(train_descriptions)
print(max_length)

def data_generator(descriptions, features, tokenizer, max_length):
    def generator():
        while True:
            for key, description_list in descriptions.items():
                feature = features[key][0]
                input_image, input_sequence, output_word = create_sequences(tokenizer, max_length, description_list, feature) # type: ignore
                for i in range(len(input_image)):
                    yield {'input_1': input_image[i], 'input_2': input_sequence[i]}, output_word[i]
    
    # Define the output signature for the generator
    output_signature = (
        {
            'input_1': tf.TensorSpec(shape=(2048,), dtype=tf.float32),
            'input_2': tf.TensorSpec(shape=(max_length,), dtype=tf.int32)
        },
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32)
    )
    
    # Create the dataset
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )
    
    return dataset.batch(32)



def create_sequences(tokenizer, max_length, desc_list, feature):
    X1, X2, y = list(), list(), list()
    # walk through each description for the image
    for desc in desc_list:
        # encode the sequence
        seq = tokenizer.texts_to_sequences([desc])[0]
        # split one sequence into multiple X,y pairs
        for i in range(1, len(seq)):
            # split into input and output pair
            in_seq, out_seq = seq[:i], seq[i]
            # pad input sequence
            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
            # encode output sequence
            out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
            # store
            X1.append(feature)
            X2.append(in_seq)
            y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)

dataset=data_generator(train_descriptions,features,tokenizer,max_length)
for (a,b) in dataset.take(1):
    print(a['input1'].shape,a['input2'].shape,b.shape)
    break

from keras.utils import plot_model

# define the captioning model
def define_model(vocab_size, max_length):

    # features from the CNN model squeezed from 2048 to 256 nodes
    inputs1 = Input(shape=(2048,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # LSTM sequence model
    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Merging both models
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    # tie it together [image, seq] [word]
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')

    # summarize model
    print(model.summary())
    plot_model(model, to_file='model.png', show_shapes=True)

    return model


# train our model
print('Dataset: ', len(train_imgs))
print('Descriptions: train=', len(train_descriptions))
print('Photos: train=', len(train_features))
print('Vocabulary Size:', vocab_size)
print('Description Length: ', max_length)

model = define_model(vocab_size, max_length)
epochs = 10

def get_steps_per_epoch(train_descriptions):
    total_sequences = 0
    for img_captions in train_descriptions.values():
        for caption in img_captions:
            words = caption.split()
            total_sequences += len(words) - 1
    # Ensure at least 1 step, even if sequences < batch_size
    return max(1, total_sequences // 32)

# Update training loop
steps = get_steps_per_epoch(train_descriptions)

# making a directory models to save our models
os.mkdir("models2")
for i in range(epochs):
    dataset = data_generator(train_descriptions, train_features, tokenizer, max_length)
    model.fit(dataset, epochs=4, steps_per_epoch=steps, verbose=1)
    model.save("models2/model_" + str(i) + ".h5")



