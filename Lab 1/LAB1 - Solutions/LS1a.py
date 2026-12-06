#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 12:45:36 2020

@author: fdiaz
"""
import skimage
from skimage.io import imread
from skimage.color import rgb2hsv, hsv2rgb, rgb2gray
import matplotlib.pyplot as plt
import numpy as np
from skimage import exposure

plt.close('all')

E1=False
E2=False
E3=False
E4=False
E5=True
E6=False
E7=False

if E1 :
    
    x = imread('dreamers.png')
    print(f"Image dimensions: {np.shape(x)}")
    if x.ndim == 3:
        print("It is a color image")
    elif x.ndim == 2:
        print("It is a gray-scale image")
    x_min = np.min(x)
    x_max = np.max(x)
    print(f"The range of intensity values is [{x_min},{x_max}]")
    
    plt.imshow(x,cmap='gray')
    plt.show()
    
    plt.figure()
    plt.imshow(x)
    plt.show()
    

if E2 :

    x=imread('peppers.png')
    plt.imshow(x)
    plt.show()
    
    x_red=x[:,:,0]
    plt.figure()
    plt.imshow(x_red,cmap='gray')
    plt.show()
    plt.figure()
    plt.imshow(x_red,cmap='jet')
    plt.show()
    
    x_redcolor=np.copy(x)
    x_redcolor[:,:,1:]=0
    plt.figure()
    plt.imshow(x_redcolor)
    plt.show()

if E3 :
    
    x=imread('peppers.png')
    plt.figure()
    # plt.subplot(2,2,1), plt.imshow(x)
    # for c in range(3):
    #     plt.subplot(2,2,c+2), plt.imshow(x[:,:,c],cmap='gray')
    
    plt.subplot(2,2,1), plt.imshow(x)
    plt.subplot(2,2,2), plt.imshow(x[:,:,0],cmap='gray'), plt.title('R')
    plt.subplot(2,2,3), plt.imshow(x[:,:,1],cmap='gray'), plt.title('G')
    plt.subplot(2,2,4), plt.imshow(x[:,:,2],cmap='gray'), plt.title('B')
    
    
    x_hsv=rgb2hsv(x)
    plt.figure()
    #plt.subplot(2,2,1), plt.imshow(x_hsv)
    plt.subplot(2,2,1), plt.imshow(x)
    plt.subplot(2,2,2), plt.imshow(x_hsv[:,:,0],cmap='gray'), plt.title('H')
    plt.subplot(2,2,3), plt.imshow(x_hsv[:,:,1],cmap='gray'), plt.title('S')
    plt.subplot(2,2,4), plt.imshow(x_hsv[:,:,2],cmap='gray'), plt.title('V')
    
    h_min=np.min(x_hsv[:,:,0])
    h_max=np.max(x_hsv[:,:,0])
    print(f"H values are between: {h_min:.1f} and {h_max:.1f}")
  
if E4 :
    N=200
    D=3
    I_red=np.zeros((N,N,D))
    I_red[:,:,0]=1
    plt.figure()
    plt.imshow(I_red)
    plt.show()
    
    I_hsv_red=rgb2hsv(I_red)
    print('HSV components for red: ', 
          I_hsv_red[1,1,0],I_hsv_red[1,1,1], I_hsv_red[1,1,2])
    
    # Now the other way, we create a HSV image and then 
    # convert it into RGB
    I_hsv_red=np.ones((N,N,D))
    # I_hsv_red[:,:,0]=np.zeros((N,N))
    I_red=hsv2rgb(I_hsv_red)
    plt.figure()
    plt.imshow(I_red)
    plt.show()
    print('RBG components: ', I_red[0,0,0], I_red[0,0,1], I_red[0,0,2])
    

    #Let's try several values for S and V
    S=0.5
    I_hsv_red[:,:,1]=S*np.ones((N,N))
    I_red=hsv2rgb(I_hsv_red)
    plt.figure()
    plt.imshow(I_red)
    plt.show()
    print('RBG components: ', I_red[0,0,0], I_red[0,0,1], I_red[0,0,2])
    
    S=0.5
    V=0.5
    I_hsv_red=np.ones((N,N,D))
    I_hsv_red[:,:,1]=S*np.ones((N,N))
    I_hsv_red[:,:,2]=V*np.ones((N,N))
    I_red=hsv2rgb(I_hsv_red)
    plt.figure()
    plt.imshow(I_red)
    plt.show()
    print('RBG components: ', I_red[0,0,0], I_red[0,0,1], I_red[0,0,2])
    
    S=0.75
    V=0.5
    I_hsv_red=np.ones((N,N,D))
    I_hsv_red[:,:,1]=S*np.ones((N,N))
    I_hsv_red[:,:,2]=V*np.ones((N,N))
    I_red=hsv2rgb(I_hsv_red)
    plt.figure()
    plt.imshow(I_red)
    plt.show()
    print('RBG components: ', I_red[0,0,0], I_red[0,0,1], I_red[0,0,2])

    # How does HSV encodes white?
    I_hsv_white=np.ones((N,N,D))
    I_hsv_white[:,:,0]=0.2 # Any value is good
    I_hsv_white[:,:,1]=0
    I_white=hsv2rgb(I_hsv_white)
    plt.figure()
    plt.imshow(I_white), plt.title('HSV white')
    plt.show()
    print('HSV white components: ', I_hsv_white[0,0,0], I_hsv_white[0,0,1], I_hsv_white[0,0,2])
    print('RGB white components: ', I_white[0,0,0], I_white[0,0,1], I_white[0,0,2])
    
if E5 :

   # Definition of an array containing the 9 colors of the 9 subimages
    c9=np.array([
              [0, 0, 0],
              [1, 0, 0],
              [0, 0, 1],
              [0, 1, 0],
              [1, 1, 0],
              [1, 0, 1],
              [0, 1, 1],
              [1, 1, 1],
              [0, 0, 0]])
    N=64
    I=np.zeros((3*N,3*N,3)) # Initialization of the complete image
    sub_I=np.ones((N,N)) # Basic subimage
    for row in range(3):
        for col in range(3):
            s_img_n=row*3+col # sub_image_number
            for c in range(3):
                I[row*N:row*N+N,col*N:col*N+N,c]=sub_I*c9[s_img_n,c]
    
    plt.figure()
    plt.imshow(I)
    plt.show()
    
if E6 :
    x=imread('dreamers.png')
    plt.imshow(x,cmap='gray')
    
    h, bins = exposure.histogram(x)
    plt.figure()
    plt.plot(bins,h)
    plt.title('Histogram (exposure)')
    
    x_float = skimage.img_as_float(x)
    h32, bins32 = exposure.histogram(x_float,nbins=32)
    plt.figure()
    plt.bar(bins32,h32,width=0.02)
    plt.title('Histogram 32 (exposure)')
    
    # h32, bin32_edges = np.histogram(x,bins=32)
    # bins32=np.arange(32)
    # plt.figure()
    # plt.plot(bins32,h32)
 
    def histogram1(x):
    			# h: vector containing the histogram
    			# b: vector containing the bins
        M, N = x.shape
        h=np.zeros((256,),dtype='int')	
        for m in range(M):
            for n in range(N):
            	h[x[m,n]]+=1
        b=np.arange(256)    
        return h, b
    
    def histogram2(x):
        h=np.zeros((256,),dtype='int')
        for b in range(256):
            h[b]=np.sum((x==b))
        b=np.arange(256)
        return h, b
    
    my_h, my_b = histogram1(x)
    plt.figure()
    plt.plot(my_b,my_h)
    plt.title('My histogram')
    
    plt.figure()
    plt.plot(my_b,my_h,'*r', label='My histogram')
    plt.plot(bins,h,label='exposure')
    plt.title('My histogram vs exposure')
    plt.legend()
    
    h_n=h/np.size(x)
    check1=np.sum(h_n)
    plt.figure()
    plt.plot(bins,h_n)
    plt.title('normalized histogram')
    
if E7 :
    x=imread('187_0070.jpg')
    plt.figure()
    plt.imshow(x)
    
    x_red=x[:,:,0]
    x_green=x[:,:,1]
    x_blue=x[:,:,2]
    
    plt.figure()
    plt.subplot(221)
    plt.imshow(x), plt.title('Original')
    plt.subplot(222)
    plt.imshow(x_red,cmap='gray'), plt.title('R')
    plt.subplot(223)
    plt.imshow(x_green,cmap='gray'), plt.title('G')
    plt.subplot(224)
    plt.imshow(x_blue,cmap='gray'), plt.title('B')
    
    h_red, bins_red = exposure.histogram(x_red)
    h_green, bins_green = exposure.histogram(x_green)
    h_blue, bins_blue = exposure.histogram(x_blue)
    plt.figure()
    plt.subplot(231), plt.imshow(x_red,cmap='gray'), plt.title('R')
    plt.subplot(234), plt.plot(bins_red,h_red), plt.title('R histogram')
    plt.subplot(232), plt.imshow(x_green,cmap='gray'), plt.title('G')
    plt.subplot(235), plt.plot(bins_green,h_green), plt.title('G histogram')
    plt.subplot(233), plt.imshow(x_blue,cmap='gray'), plt.title('B')
    plt.subplot(236), plt.plot(bins_blue,h_blue), plt.title('B histogram')
