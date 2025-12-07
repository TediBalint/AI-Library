using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks
{
	public class RNNStack : RNNModel
	{
		private List<RNN> rnn_layers;
		private RNN rnn_layer_1;
		private LinearLayer output_layer;
		public RNNStack(int network_depth, int input_size, int hidden_size, int output_size)
		{
			rnn_layer_1 = new RNN(input_size, hidden_size);
			rnn_layers = new List<RNN>(network_depth-1);
			for (int i = 0; i < network_depth - 1; i++) rnn_layers.Add(new RNN(hidden_size, hidden_size));
			output_layer = new LinearLayer(hidden_size, output_size);
			param_layers = [rnn_layer_1, .. rnn_layers, output_layer];
		}
		public override (List<Value>, List<List<Value>>) Forward(List<Value> x, List<List<Value>> hidden_state)
		{
			List<List<Value>> hiddens = new List<List<Value>>();
			(List<Value> output, List<Value> hidden) = rnn_layer_1.Forward(x, hidden_state[0]);
			hiddens.Add([.. hidden]);
			for (int i = 0; i < rnn_layers.Count; i++)
			{
				(output, hidden) = rnn_layers[i].Forward(output, hidden_state[i + 1]);
				hiddens.Add([.. hidden]);
			}
			return (output_layer.Forward(output), hiddens);
		}
	}
}
