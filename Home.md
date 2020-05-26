# Mask R-CNN for Swapbody Detection and Edge Approximation

This student-project has been carried out at Kamag Transport Technik, Ulm as a part of my masters program of Commercial Vehicle Technology at the University of Kaiserslautern. The project is an implementation of [Mask R-CNN](https://arxiv.org/abs/1703.06870) on Python 3, Keras, and TensorFlow. The source code is forked from [matterport/Mask_RCNN](https://github.com/matterport/Mask_RCNN). The model generates bounding boxes and segmentation masks for each instance of an object in the image. The backbone of the model is Resnet101 with Feature Pyramid Network. We have trained the model on our custom dataset of containers/swapbodies. We have used the generated masks to approximate the edges of the swapbody using [Ramer-Douglas-Peucker Algorithm](https://en.wikipedia.org/wiki/Ramer%E2%80%93Douglas%E2%80%93Peucker_algorithm) and [Hough Transformation](https://en.wikipedia.org/wiki/Hough_transform). Later we extended the work to estimate the pose from the corresponding points and geometrical constraints.
<p align="middle">
<img src="https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/pose_estimation.gif?raw=true">



The repository includes:
* Source code of Mask R-CNN built on Resnet101 backbone and FPN.
* Training code for swapbody dataset. (swapbody.py)
* Code to approximate the edges of the swapbody.
* Code to estimate the pose using geometrical constraints.

## Preparing the Dataset

To create the dataset we have selected 656 images and annotated them into two classes(1.back & 2.side) using Labelme.

![Labeled Images](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/132.jpg?raw=true)

## Training and Inference

We have trained the model on our swapbody dataset. At the beginning we trained with small datasets(30,80,200 images), gradually we have increased the size of the dataset. After training we have implemented the trained model on our test images.  With the increase in the size of the dataset, the accuracy of the segmentation has improved. However after 200 images, the model performance started to plateau. We used
transfer learning, starting with Coco weight as mentioned in the source repository and later taking our trained weights from the previous trainings. The model is detecting the swapbody sides accurately and providing segmented image instances as masks. Although the masks provide give us the pixelwise location the containers faces, it is not convenient to use the masks directly to obtain the exact edges.
<p float="left">
<img src="https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/Figure_1.png?raw=true" width="450"/> 
<img src="https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/20191203T1116_w136.png?raw=true" width="400"/> 
</p>


**Timing:** The training is carried out in the virtual machine of Microsoft azure(NC6-Promo). The system consists of Tesla K80 GPU. To train the model on the Nvidia Tesla K80 GPU, it took 118 hours for 500 epochs with 100 training steps and 50 validation steps per epoch. We used 2 images per
GPU, making 2 image mini batch per step. For interference, when run on virtual machine it took ~1 second per image. When run only on CPU, the model takes 6 to 8 seconds depending on the size of the image and number of detection.

## Polygon approximation from the detected mask

In order to get the exact edges, we separated the detected masks and obtained contours from the masks. And then from the contour we obtained the polylines using the [Ramer-Douglas-Peucker](https://en.wikipedia.org/wiki/Ramer%E2%80%93Douglas%E2%80%93Peucker_algorithm) algorithm.

![Ramer-Douglas_Peucker](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/RDP,_varying_epsilon.gif?raw=true)

<img src="https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/contour2polyline.png?raw=true" width="425"/> <img src="https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/contour2polylines.png?raw=true" width="425"/> 

![Mask2polyline](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/20191203T1117_w136.png?raw=true)

## Edge Approximation from Hough Transformation

Based on the detected masks, we cropped the images to get the individual swapbody faces. Later we obtained binary images using canny edge detector. On the binary image we have applied hough transformation to get the prominent lines. 

![Hough_Line](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/Mask2_with_hough.png?raw=true)

At the end with the help of the polygon corner points we took the nearest lines to approximate the swapbody edges.

![Edge Approximation](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/20200109T1130_w0229.png?raw=true)

![Final](https://github.com/raisulzaeem/Mask_RCNN/blob/master/assets/20200109T1128_w0229.png?raw=true)

## Pose Estimation
Given that the four corner points of the back wall of the swapbody are known, with the help of the camera intrinsics and swapbody dimensions, the pose of the swapbody is calculated with inverse projeciton. The pose describes both the local and global orientation of the swapbody. To validate the detection of the swapbody, we re-projected the swapbody with the detected pose to the image and compared with the original image.


3D object detection or pose estimation from a 2D image is generally an ill posed problem. However, with strong prior information such as the dimensions of the object and under certain condition, it is possible to estimate the pose of the swapbody. In our case, camera intrinsics are known. The dimension of the swapbody is also known. Let’s assume the principal axis of the camera is horizontal and hence no rotation around x and z axis. If we consider the top right corner as our center of the world coordinate system and the swapbody edges as the axis of the coordinate system, we can represent the projection of any points of the swapbody to the image with the following representation:

\begin{align*}
    \omega\begin{bmatrix}x_p\\y_p\\1\end{bmatrix} = K \begin{bmatrix}\cos{\theta} & 0 & \sin{\theta} & t_x \\0 & 1 & 0 & t_y\\-\sin{\theta} & 0 & \cos{\theta} & t_z\end{bmatrix} \begin{bmatrix}X\\Y\\Z\\1\end{bmatrix} 
\end{align*}

Where $K$ is the internal matrix, $\theta$ is the egocentric orientation of the vehicle, $(t_x, t_y, t_z)$ is the position of the world coordinate system with respect to the camera coordinate system. $(X,Y,Z)$ is any point on world coordinate system and $(x_p,y_p)$ is the corresponding point in the image. Let’s denote the swapbody height as $H$, width as $W$. Then the coordinate points for four corners of the swapbody back side are as following:

$$
(X,Y,Z) &= (0,0,0)\\
(X,Y,Z) &= (W,0,0)\\
(X,Y,Z) &= (W,H,0)\\
(X,Y,Z) &= (0,H,0)$$

$$\int_\Omega \nabla u \cdot \nabla v~dx = \int_\Omega fv~dx$$
