using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model.Layers
{
	public class LinearLayer : ILayer
	{
		private List<Neuron> neurons;
		public LinearLayer(int inputs, int outputs, Func<Value, Value>?activation = null)
		{
			neurons = new List<Neuron>();
			for (int i = 0; i < outputs; i++) neurons.Add(new Neuron(inputs, activation));
		}
		public List<Value> Forward(List<Value> x)
		{
			List<Value> outs = new List<Value>();
			foreach (Neuron neuron in neurons) outs.Add(neuron.Forward(x));
			return outs;
		}
		public List<Value> Parameters()
		{
			List<Value> parameters = new List<Value>();
			foreach (Neuron neuron in neurons) foreach (Value param in neuron.Parameters()) parameters.Add(param);
			return parameters;
		}
	}
}
