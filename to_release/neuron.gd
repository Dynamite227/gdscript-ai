class_name Neuron extends Resource

var inputs: Array = []
var outputs: Array = [] 
var bias: float = 0.0
var neuronIndex: int = 0
var neuronVisual: Sprite2D 
var value = 5.5

var weights: Array = []

var errorTerm: float = 0.0  # For backpropagation

