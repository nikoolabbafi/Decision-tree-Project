import pandas as pd
import numpy as np

class Node():  #threshold : <30 or =30 or > 30 -> astane
    def __init__(self, feature=None, children=None, thresholds = None , info_gain_or_gini = None , value = None,TODO="Other information about that node you wana show and need."):
        # TODO: Initialize node attributes
        self.feature = feature
        self.children = children
        self.thresholds = thresholds
        self.info_gain_or_gini = info_gain_or_gini
        self.value = value
        

class DecisionTree():
    def __init__(self, mode= None, max_Depth=float("inf"), min_Samples=2,
                 min_Leaf = 1, pruning_threshold= None,root = None, TODO="Any desired hyperparameters"):
       # You can change all class properties for better performance!
       # TODO: Initialize tree hyperparameters and root node
        self.root = root
        self.mode = mode
        self.max_Depth = max_Depth
        self.min_Samples = min_Samples
        self.pruning_threshold = pruning_threshold # -> not using it in my code , i just write it to pass test cases
        self.min_Leaf = min_Leaf


   

    def _create_Tree(self, X, Y, depth=0 , parent_value = None):
    
       # # if there is no data -> use the majority of its parent
        if len(Y) == 0:
            print(f"[We have empty node  at depth {depth}] -> so use  parent value: {parent_value}")
            return Node(value= parent_value)
        

        num_Samples = len(Y)
        unique_labels = np.unique(Y)

        #  Stop condition
        if len(unique_labels) == 1 or num_Samples < self.min_Samples or depth >= self.max_Depth: 

            value_of_leaf = self._calculate_Value(Y)
            return Node(value=value_of_leaf)

        # choose the best feature and verify gain/gini not negative
        best_Feature = self._get_best_Feature(X, Y)
        if best_Feature.info_gain_or_gini < 0:

            value_of_leaf = self._calculate_Value(Y)
            return Node(value=value_of_leaf)

        

        
        # start for creating tree
        children = []
        thresholds = []
        feature_name = best_Feature.feature
        valid_split = True # min_leaf


        # calc majority to use it for children
        current_majority = self._calculate_Value(Y)

       
        for feature_val in X[feature_name].unique(): 

            mask = X[feature_name] == feature_val  # boolean array
            Xi = X.loc[mask].drop(columns=[feature_name])
            Yi = Y[mask]
            child = self._create_Tree(Xi, Yi, depth + 1 ,parent_value = current_majority)
            # check min_leaf
            if len(Yi) < self.min_Leaf:
                valid_split = False
                break
           
            #thresholds.append(feature_val) → cause error in predict in enumarator -> replace list with number

            children.append(child)
            thresholds.append(feature_val)

        # print(children[0].thresholds) -> debugging

        # check min_leaf
        if not valid_split or len(children) == 0:
            value_of_leaf = self._calculate_Value(Y)
            return Node(value=value_of_leaf)
        
        # print(thresholds) -> for debugging and ensure that append to thresolds and not empty
        
        return Node(feature=feature_name,
                    children=children,
                    info_gain_or_gini=best_Feature.info_gain_or_gini,
                    thresholds= thresholds,)


    def _get_best_Feature(self, X, Y):
        if self.mode == "gain":
           # TODO: Calculate information gain for each feature
            dict_infos = {}
            for col , value in X.items() :
                dict_infos[col] = self._information_Gain(value , X , Y)  # value should be pandas series

            # find max
            node_feature = max(dict_infos , key=dict_infos.get)
            node_info = dict_infos[node_feature]
            

            

        elif self.mode == "gini":
           # TODO: Calculate gini split for each feature
            dict_infos = {}
            for col , value in X.items() :
                dict_infos[col] = self._gini_Split(value , X , Y)

            node_feature = min(dict_infos , key=dict_infos.get)
            node_info = dict_infos[node_feature]
            

        
        # TODO: Select and return best feature as Node
        node = Node(feature= node_feature , info_gain_or_gini= node_info )
        return node

        
        
    def _information_Gain(self, feature, X, Y):
        
 
        def entropy(y):
           # TODO: Calculate entropy for target variable
            types , count= np.unique(y , return_counts= True)
            total_count = np.sum(count)  # makhraj 
        
            probs = count / total_count   #  An **array** that count the probability of each target class
            probs = probs[probs > 0]

            final_entropy = -np.sum(probs * np.log2(probs))
        
            return final_entropy
           

        # new_feature= feature.to_numpy()  # use to_numpy  for converting . feature.valuse() we can use too
        # values  = np.unique(new_feature )
        total_entropy = 0
        for item in feature.unique() :
            step =  (feature == item)   # boolean array -> GPT
            y_entropy = Y[step]

            total_entropy += (np.sum(step) / len(step)) * entropy(y_entropy) #np.sum(step) -> just count the true items



        entropy_target = entropy(Y)
        return entropy_target - total_entropy



        
    def _gini_Split(self, feature, X, Y):
        
        def gini(y):
           # TODO: Calculate gini impurity for target variable
           values , counts = np.unique(y , return_counts=True)
           total_count = np.sum(counts)

           return 1 - np.sum((counts / total_count)** 2)
        


        total_gini = 0
        for value in feature.unique():
            # TODO: Calculate weighted gini for each value
            bool_array = (value == feature)
            y_step = Y[bool_array]
            total_gini += (np.sum(bool_array) / len(bool_array)) * gini(y_step)

            
        # TODO: Return gini split value
        return total_gini
        

    def _calculate_Value(self, Y):
        # Where is it used and what does it do? -> for value of leaf
        return max(set(Y), key=list(Y).count)

    def fit(self, X_Train, Y_Train):

         # give me the majority of parent class -> why we use it? 
         #because if a node by that parent is empty we use the majority amount of its paretnt :))
        root_majority = self._calculate_Value(Y_Train)
        self.root = self._create_Tree(X_Train, Y_Train, parent_value= root_majority)

    def predict(self, X):   # the out put is the array of Y

        predicts = []
        
        def _move_Tree(sample, root):
            # TODO: If leaf node return pred value, Or find recursively leaf node
            if root.value is not None:
                return root.value
            
      
            featurr = root.feature
            feature_val = sample[featurr]

            # print(root.thresholds) -> debuging

            for i, threshold in enumerate(root.thresholds):
                    if feature_val == threshold:
                        return _move_Tree(sample, root.children[i])
           
            return _move_Tree(sample, root.children[-1])
        
        for _, item in X.iterrows():  # X.values is wrong we should use X.iterrows / because the format of data in test cases is differ from real data :)
            predicts.append(_move_Tree(item , self.root))

        return predicts

      
        
    
