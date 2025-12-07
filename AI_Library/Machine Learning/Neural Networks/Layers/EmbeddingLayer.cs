using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Machine_Learning.Neural_Networks.Layers
{
    public class EmbeddingLayer : ILayer
    {
        private List<List<Value>> weights;
        public EmbeddingLayer(int embedding_size, int vocab_size)
        {
            weights = RandomGen.GetRandMat(0, 0.02, vocab_size, embedding_size);
        }
        public List<Value> Forward(List<Value> x)
        {
            if (x.Count == 1) return weights[(int)Math.Round(x[0].data)];
            Debug.Assert(x.Count == weights.Count, $"Weight size ({weights.Count}) and Input size ({x.Count}) don't match in embedding_layer");
            for (int i = 0; i < x.Count; i++)
            {
                if (x[i].data > 0.99 && x[i].data < 1.01) return [i];
            }
            throw new Exception("Embedding failed (probably issue in Onehot encoding)");
        }

        public List<Value> Parameters()
        {
            List<Value> output = new List<Value>();
            foreach (List<Value> embed in weights) output.AddRange(embed);
            return output;
        }
    }
}