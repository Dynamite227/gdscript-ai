extends Node

@export var inputs: Array = []
@export var numOutputs: int = 2
@export var numHiddenLayers: int = 1
@export var numNeuronsPerLayer: int = 5
@export var learningRate: float = 0.01



var reward: float = 0.0

var outputs: Array = []
var allLayers: Array = []
var cost: float = 0.0
var target: Array = [0.9345]  
func _ready():
	print("Initializing neural network...")
	_setup_network()
	print("Neural network initialized with", allLayers.size(), "layers.")
	create_visuals()
	
	
func _process(delta):



	step()


func _setup_network():
	for i in range(numOutputs):
		var randomTarget = randf_range(-1.0, 1.0)
		if randomTarget == 0.0:
			randomTarget = 0.1  
		target.append(randomTarget)
	allLayers = _create_layers()
	print("Neural network created with", allLayers.size(), "layers.")
	connect_layers()

func _create_layers():
	var layers: Array = []
	

	var input_layer = HiddenLayer.new()
	input_layer.numNeurons = inputs.size()
	input_layer._setup()
	input_layer.layertype = "input"
	input_layer.layerIndex = 0
	layers.append(input_layer)
	
	for i in range(numHiddenLayers):
		var hidden_layer = HiddenLayer.new()
		hidden_layer.numNeurons = numNeuronsPerLayer
		hidden_layer.layertype = "hidden"
		hidden_layer.layerIndex = i + 1
		hidden_layer._setup()
		layers.append(hidden_layer)
	

	var output_layer = HiddenLayer.new()
	output_layer.numNeurons = numOutputs
	output_layer.layertype = "output"
	output_layer.layerIndex = numHiddenLayers + 1
	output_layer._setup()
	layers.append(output_layer)
	
	return layers

func connect_layers():
	for i in range(allLayers.size()):
		if i > 0:
			allLayers[i]._connect_to_previous_layer(allLayers[i - 1])

		elif i == 0:
			pass

func create_visuals(): 
	for layer in allLayers:
		for neuron in layer.neurons:
			var visual = Sprite2D.new()
			visual.texture = CanvasTexture.new()
			visual.scale = visual.scale * 25
			visual.position = Vector2(layer.layerIndex * 100, neuron.neuronIndex * 100)  
			neuron.neuronVisual = visual
			add_child(visual)

	for layer in allLayers:
		for neuron in layer.neurons:
			for input_neuron in neuron.inputs:
				var line = Line2D.new()
				line.points = [input_neuron.neuronVisual.position, neuron.neuronVisual.position]
				line.width = 2
				add_child(line)



func _feed_forward() -> Array:

	var input_layer = allLayers[0]
	for i in range(input_layer.neurons.size()):
		if i < inputs.size():
			input_layer.neurons[i].value = inputs[i]

			input_layer.neurons[i].value = clamp(input_layer.neurons[i].value, -10.0, 10.0)
		else:
			input_layer.neurons[i].value = 0.0
	
	var finalOutputs: Array = []
	var output_layer = allLayers[allLayers.size() - 1]
	for i in range(allLayers.size() - 1):
		var current_layer = allLayers[i]
		var next_layer = allLayers[i + 1]
		
		var nextOut = current_layer.calculate_outputs(next_layer)
		current_layer.set_output_values(next_layer, nextOut)
		if i == allLayers.size() - 2:
			
			for neuron in next_layer.neurons:
				finalOutputs.append(neuron.value)
	
	print("Final outputs:", finalOutputs)
	

	return finalOutputs

func cost_function(atarget : Array, prediction : Array):

	var acost: float = 0.0

	for i in range(atarget.size()):
		if i > atarget.size() - 1:
			break
		elif i > prediction.size() - 1:
			break
		else:
			acost += (atarget[i] - prediction[i]) ** 2

	acost = acost / atarget.size()


	print("Cost calculated:", acost)
	return acost

func backward_propagation(atarget: Array):
	var i = allLayers.size() - 1
	var outputErrorTerms = []
	while i >= 0:
		var layer = allLayers[i]
		if layer.layertype == "output":
			layer.calculate_error_term(atarget, [])
			outputErrorTerms = layer.neuronErrorTerms



		if layer.layertype == "hidden":
			layer.calculate_error_term(atarget, outputErrorTerms)
		i -= 1
	i = allLayers.size() - 1
	while i >= 0:
		var layer = allLayers[i]
		layer._update_weights(learningRate, allLayers.size(), allLayers[i + 1] if i < allLayers.size() - 1 else null)
		layer._update_biases(learningRate)
		i -= 1


func step():


	outputs = _feed_forward()
	

	var hasNaN = false
	for output in outputs:
		if is_nan(output) or is_inf(output):
			hasNaN = true

			break
	
	if not hasNaN:
		cost = cost_function(target, outputs)
		backward_propagation(target)
